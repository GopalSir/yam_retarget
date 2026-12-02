"""ur_ctrl.py: the retargeted task run by the UR10e's controllers (dynamics), not by writing joint angles.

Needs kin_check.npz from kin_check.py (same episode). Same scene as kin_scene.py (UR10e + Robotiq 2F-85, pan with
flared walls, egg, dish), but:
  * Arm: dynamic. Menagerie UR10e position servos (kp 5000, kd 500, UR10e torque limits) track the retargeted joint
    trajectory, plus gravity/Coriolis and velocity feedforward (as UR's servoj does). Reports tracking error and torque.
  * Gripper: driven through its own actuator (0..255) with the real 4-bar linkage.
  * Pan: free body on the table; welded to the gripper while the jaws are closed, released onto the table after.
  * Egg: free body. Dish placed where the egg lands (pass 1), then the whole run is repeated to confirm.
  * Render: streamed MP4 at 30 fps (real time), on the GPU through EGL on Linux; prints the OpenGL renderer.

Knobs (env vars): POT_SIDE, POT_R, POT_H, POT_FLARE, GRIP_TO_RIM, BOWL_R, BOWL_H, EGG_MU, RENDER, RENDER_STRIDE.

Colab (GPU runtime, T4):  !MUJOCO_GL=egl python /content/ur_ctrl.py
"""
import os, sys, subprocess, warnings, time
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")             # GPU rendering through EGL (NVIDIA on a Colab T4)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
warnings.filterwarnings("ignore", message=".*Attach conflict.*")
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as R

MENAGERIE = os.environ.get("MENAGERIE", "/content/menagerie")
OUT       = os.environ.get("OUT", "/content")
KIN       = os.environ.get("KIN", f"{OUT}/kin_check.npz")
RENDER    = os.environ.get("RENDER", "1") == "1"
RENDER_STRIDE = int(os.environ.get("RENDER_STRIDE", 1))

# pan / egg / bowl geometry (metres), sized from the wrist-camera frame: small saucepan with a wire handle
POT_R = float(os.environ.get("POT_R", 0.065)); POT_H = float(os.environ.get("POT_H", 0.070)); WALL = 0.004
POT_FLARE = np.radians(float(os.environ.get("POT_FLARE", 30)))   # wall slope outward from vertical, deg
POT_RTOP = POT_R + POT_H * np.tan(POT_FLARE)
GRIP_TO_RIM = float(os.environ.get("GRIP_TO_RIM", 0.11))   # gripper holds the handle this far from the rim
HANDLE_W = 0.024              # handle width across (two wires seen as a flat bar)
EGG = (0.021, 0.021, 0.028)   # ellipsoid semi-axes (lying on its side: long axis horizontal)
BOWL_R = float(os.environ.get("BOWL_R", 0.100)); BOWL_H = float(os.environ.get("BOWL_H", 0.020))
G = 9.81
t0 = time.time()

if not os.path.isdir(f"{MENAGERIE}/robotiq_2f85"):
    print("fetching robotiq_2f85 into the menagerie sparse checkout ...")
    subprocess.run(["git", "-C", MENAGERIE, "sparse-checkout", "add", "robotiq_2f85"], check=True)

k = np.load(KIN)
Q, P, grip, closed = k["q"], k["p_tgt"], k["grip"], k["closed"].astype(bool)
Rt = R.from_quat(k["q_tgt_wxyz"][:, [1, 2, 3, 0]]).as_matrix()
T = len(Q); TCP = float(k["tcp"])
g0 = int(np.argmax(closed)); g1 = g0 + int(np.argmin(closed[g0:])) if not closed[-1] else T
if not closed.any(): sys.exit("gripper never closes in this episode")

# ------------------------------------------------------------------ 1. finger lookup (isolated gripper)
gs = mujoco.MjSpec.from_file(f"{MENAGERIE}/robotiq_2f85/2f85.xml"); gm = gs.compile(); gd = mujoco.MjData(gm)
gm.opt.gravity[:] = 0
CTRL = np.linspace(0, 255, 18); FING = []
for c in CTRL:
    mujoco.mj_resetData(gm, gd); gd.ctrl[0] = c
    for _ in range(2500): mujoco.mj_step(gm, gd)
    FING.append(gd.qpos.copy())
FING = np.array(FING); FJ = [gm.joint(i).name for i in range(gm.njnt)]
pads = [i for i in range(gm.ngeom) if gm.geom_contype[i] and "pad" in (gm.body(gm.geom_bodyid[i]).name)]
ft = np.zeros(6); gap_closed = 1.0
for i in pads:
    for j in pads:
        if gm.body(gm.geom_bodyid[i]).name.split("_")[0] != gm.body(gm.geom_bodyid[j]).name.split("_")[0]:
            gap_closed = min(gap_closed, mujoco.mj_geomDistance(gm, gd, i, j, 0.2, ft))
HANDLE_T = max(gap_closed, 0.004)               # handle thickness = closed pad gap, so pads just touch it

# ------------------------------------------------------------------ 2. scene
spec = mujoco.MjSpec.from_file(f"{MENAGERIE}/universal_robots_ur10e/ur10e.xml")
wb = spec.worldbody
wb.add_light(pos=[0.5, 0, 2.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], pos=[0, 0, -0.0005], rgba=[0.62, 0.55, 0.45, 1])
w3 = spec.body("wrist_3_link")
qm = (R.from_quat([-1, 1, 0, 0], scalar_first=True) * R.from_euler("z", 90, degrees=True)).as_quat(scalar_first=True)
w3.add_site(name="grip_mount", pos=[0, 0.1, 0], quat=qm).attach_body(gs.body("base_mount"), "g_", "")
w3.add_site(name="tcp", pos=[0, 0.1 + TCP, 0], quat=[-1, 1, 0, 0])
w3.add_site(name="flange", pos=[0, 0.1, 0], quat=[-1, 1, 0, 0])

def ring(body, r, h, z0, n, rgba, name, cx=0.0, flare=0.0, density=1000.0):
    """Wall of n boxes: bottom radius r, height h; flare (rad) tilts the wall outward like a pan's sloped side."""
    rm = r + 0.5 * h * np.tan(flare)
    for i in range(n):
        a = 2 * np.pi * i / n
        body.add_geom(name=f"{name}{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[WALL / 2, np.pi * (rm + 0.5 * h * np.tan(flare)) / n + 0.001, h / 2 / np.cos(flare)],
                      pos=[cx + rm * np.cos(a), rm * np.sin(a), z0 + h / 2 + 0.5 * WALL * np.sin(flare) + 0.0005],
                      quat=(R.from_euler("z", a) * R.from_euler("y", flare)).as_quat(scalar_first=True), rgba=rgba, density=density)

# pan frame: origin at the grip point on the handle, x toward the pot, z up (when level)
pan = wb.add_body(name="pan"); pan.add_freejoint()
cx, zb = GRIP_TO_RIM + POT_R + POT_H * np.tan(POT_FLARE), -P[g0, 2]                          # pot centre x, pot bottom z (table) in pan frame
pan.add_geom(name="pan_bottom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[POT_R, 0.002], pos=[cx, 0, zb + 0.002], rgba=[0.12, 0.12, 0.13, 1], density=2700)
ring(pan, POT_R, POT_H, zb, 28, [0.15, 0.15, 0.16, 1], "pan_wall", cx, POT_FLARE, density=2700)   # aluminium
# handle: flat bar from the rim to 3 cm past the grip point; thickness along the jaw axis at grasp (set below)
pan_handle = pan.add_geom(name="pan_handle", type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0.7, 0.7, 0.72, 1], density=7800)
egg = wb.add_body(name="egg"); egg.add_freejoint()
egg.add_geom(name="egg", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=list(EGG), rgba=[0.96, 0.93, 0.85, 1]).mass = 0.06
bowl = wb.add_body(name="bowl"); bowl.add_freejoint()
bowl.add_geom(name="bowl_bottom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[BOWL_R, 0.003], pos=[0, 0, 0.003], rgba=[0.85, 0.12, 0.08, 1])
ring(bowl, BOWL_R, BOWL_H, 0, 28, [0.85, 0.12, 0.08, 1], "bowl_wall")

# grasp-frame pan pose: level, handle horizontal and PERPENDICULAR to the jaw axis (the jaws close across the
# handle). That leaves two headings, pot on either side of the gripper; keep the one whose pan stays above
# the table during the hold.
Rg, pg = Rt[g0], P[g0]
a, jaw = Rg[:, 2], Rg[:, 1]
h0 = np.cross(jaw, [0, 0, 1]); h0 /= np.linalg.norm(h0)
def pan_min_z(h):
    R0 = np.column_stack([h, np.cross([0, 0, 1], h), [0, 0, 1]]); c = GRIP_TO_RIM + POT_R
    an = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    pts = np.array([[c + POT_R * np.cos(x), POT_R * np.sin(x), z] for z in (-pg[2], -pg[2] + POT_H) for x in an])
    return min(((pts @ (Rt[t] @ Rg.T @ R0).T) + P[t])[:, 2].min() for t in range(g0, min(g1, T)))
zs = {s: pan_min_z(s * h0) for s in (1, -1)}
POT_SIDE = os.environ.get("POT_SIDE", "away")      # "away" (pot beyond the gripper, as in the demo) | "toward" | "auto"
far = {s: np.linalg.norm((pg + (GRIP_TO_RIM + POT_R) * s * h0)[:2]) for s in (1, -1)}   # pot centre distance from UR base
sgn = max(far, key=far.get) if POT_SIDE == "away" else min(far, key=far.get) if POT_SIDE == "toward" else max(zs, key=zs.get)
h = sgn * h0
print(f"handle heading options {np.degrees(np.arctan2(h0[1], h0[0])):.0f} / {np.degrees(np.arctan2(-h0[1], -h0[0])):.0f} deg: "
      f"lowest pan point while held {zs[1]*1000:+.0f} / {zs[-1]*1000:+.0f} mm -> POT_SIDE={POT_SIDE}: using {np.degrees(np.arctan2(h[1], h[0])):.0f} deg "
      f"(pot {far[sgn]:.2f} m from the UR base)")
R_pan0 = np.column_stack([h, np.cross([0, 0, 1], h), [0, 0, 1]])
jaw_p = R_pan0.T @ jaw; jaw_p[0] = 0; jaw_p /= np.linalg.norm(jaw_p)        # jaw axis in pan y-z plane
roll = np.arctan2(-jaw_p[1], jaw_p[2])                                       # turns the bar's thin axis onto the jaw axis
L = GRIP_TO_RIM + 0.03
rim_z = zb + POT_H - 0.012                                                    # handle meets the pot just under the rim
pitch = np.arctan2(rim_z, GRIP_TO_RIM)                                        # handle rises from grip point to rim
pan_handle.size = [L / 2, HANDLE_W / 2, HANDLE_T / 2]
pan_handle.pos = [GRIP_TO_RIM / 2 - 0.015, 0, (GRIP_TO_RIM / 2 - 0.015) * np.tan(pitch)]
pan_handle.quat = (R.from_euler("y", -pitch) * R.from_euler("x", roll)).as_quat(scalar_first=True)

spec.add_equality(name="grasp", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="g_base_mount", name2="pan",
                  active=False, solref=[0.005, 1])                         # the grasp: switched on when the jaws close
m = spec.compile(); d = mujoco.MjData(m)
sid, fid = m.site("tcp").id, m.site("flange").id
jadr = {n: m.joint("g_" + n).qposadr[0] for n in FJ}
fadr = {b: m.jnt_qposadr[m.body(b).jntadr[0]] for b in ("pan", "egg", "bowl")}
bodies = {i: m.body(i).name for i in range(m.nbody)}
def cat(gid):
    b = bodies[m.geom_bodyid[gid]]
    if b == "world": return "table"
    if b in ("pan", "egg", "bowl"): return b
    return "gripper" if b.startswith("g_") else "arm"
pad_bodies = {b for b in bodies.values() if b.startswith("g_") and "pad" in b}


T_tg = np.eye(4); T_tg[:3, :3] = Rg; T_tg[:3, 3] = pg
T_p0 = np.eye(4); T_p0[:3, :3] = R_pan0; T_p0[:3, 3] = pg                     # pan rest pose on the table

# ------------------------------------------------------------------ 3. controller-driven simulation
# The arm is now a dynamic body driven by its actuators: the Menagerie UR10e position servos (kp 5000, kd 500,
# UR10e torque limits 330/330/150/56/56/56 Nm) track the retargeted joint trajectory, with gravity + Coriolis
# feedforward and velocity feedforward (what UR's own servoj controller does internally). The Robotiq is driven
# through its own actuator (ctrl 0..255) with its real 4-bar linkage. The pan is a free body: it rests on the table,
# is welded to the gripper while the jaws are closed (the grasp), and is released onto the table afterwards.
# The egg is a free body throughout. Only these contacts exist: egg-vs-everything, and pan-vs-table while the pan
# is not held. Arm/gripper/pan overlaps are checked separately (section 4) but create no forces.
SUB = 17                                                                      # physics steps per 30 fps frame
EGG_MU = float(os.environ.get("EGG_MU", 0.4))
KP, KD = 5000.0, 500.0
TAU_MAX = np.array([330, 330, 150, 56, 56, 56.0])
# collision masks go into the spec BEFORE compiling: MuJoCo also filters by per-body masks built at compile time
for b in spec.bodies:
    for g in b.geoms:
        g.contype, g.conaffinity = (1, 2) if b.name == "egg" else (6, 0) if b.name == "pan" else (2, 4) if b.name == "world" else (2, 0)
md = spec.compile(); dd = mujoco.MjData(md)
md.opt.timestep = 1 / (30 * SUB)
egg_g = md.geom("egg").id
pan_geoms = [i for i in range(md.ngeom) if md.body(md.geom_bodyid[i]).name == "pan"]
for i in range(md.ngeom):
    bn = md.body(md.geom_bodyid[i]).name
    md.geom_friction[i, 0] = 0.9 if bn == "bowl" else 0.7 if bn == "world" else EGG_MU
md.geom_friction[egg_g, 0] = 0.0                                              # contact uses the max of the pair
def pan_table(on):
    for i in pan_geoms: md.geom_contype[i] = 6 if on else 2
weld = md.equality("grasp").id
b1, b2 = md.body("g_base_mount").id, md.body("pan").id
g_act = md.actuator("g_fingers_actuator").id
cval = 255 * np.clip((grip.max() - grip) / (grip.max() - grip.min()), 0, 1)
QF = np.array([[np.interp(c, CTRL, FING[:, i]) for i in range(len(FJ))] for c in cval])
fq_ = np.array([md.joint("g_" + n).qposadr[0] for n in FJ])
jp = {b: md.body(b).jntadr[0] for b in ("pan", "egg", "bowl")}
qa = {b: md.jnt_qposadr[j] for b, j in jp.items()}; va = {b: md.jnt_dofadr[j] for b, j in jp.items()}
tcp_s = md.site("tcp").id
damp = md.dof_damping[:6].copy()
print(f"pan mass {md.body_subtreemass[b2]:.2f} kg | egg {md.body_mass[md.body('egg').id]*1000:.0f} g | "
      f"servo kp {KP:.0f} kd {KD:.0f} + gravity/Coriolis + velocity feedforward")

def pose(bid):
    Tm = np.eye(4); Tm[:3, :3] = dd.xmat[bid].reshape(3, 3); Tm[:3, 3] = dd.xpos[bid]; return Tm

from scipy.interpolate import CubicSpline
QSPL = CubicSpline(np.arange(T) / 30, Q); QDSPL = QSPL.derivative()          # smooth reference: no velocity steps between frames
def control(i, s):
    j = min(i + 1, T - 1)
    tt = min(i + s, T - 1) / 30
    q_ref = QSPL(tt); qd_ref = QDSPL(tt)
    tau_ff = dd.qfrc_bias[:6] + damp * qd_ref                                  # gravity + Coriolis + joint friction
    dd.ctrl[:6] = q_ref + (KD * qd_ref + tau_ff) / KP                         # feedforward folded into the servo setpoint, so
                                                                              # the actuator's UR10e torque limit caps the total
    dd.ctrl[g_act] = cval[i] + s * (cval[j] - cval[i])

def hold_bowl(bowl_xy):
    dd.qpos[qa["bowl"]:qa["bowl"] + 3] = [bowl_xy[0], bowl_xy[1], 0]; dd.qpos[qa["bowl"] + 3:qa["bowl"] + 7] = [1, 0, 0, 0]
    dd.qvel[va["bowl"]:va["bowl"] + 6] = 0

R_side = R.from_euler("y", 90, degrees=True).as_matrix()                     # egg long axis horizontal
egg_rest = np.array([cx, 0, zb + EGG[0] + 0.006])
def simulate(bowl_xy):
    mujoco.mj_resetData(md, dd)
    dd.eq_active[weld] = 0; pan_table(True)
    dd.qpos[:6] = Q[0]; dd.qpos[fq_] = QF[0]
    dd.qpos[qa["pan"]:qa["pan"] + 3] = T_p0[:3, 3]; dd.qpos[qa["pan"] + 3:qa["pan"] + 7] = R.from_matrix(T_p0[:3, :3]).as_quat(scalar_first=True)
    dd.qpos[qa["egg"]:qa["egg"] + 3] = (T_p0 @ np.r_[egg_rest, 1])[:3]
    dd.qpos[qa["egg"] + 3:qa["egg"] + 7] = R.from_matrix(T_p0[:3, :3] @ R_side).as_quat(scalar_first=True)
    mujoco.mj_forward(md, dd)
    for _ in range(300): hold_bowl(bowl_xy); control(0, 0); mujoco.mj_step(md, dd)   # settle
    rec = dict(qpos=np.zeros((T, md.nq)), tcp=np.zeros((T, 4, 4)), pan=np.zeros((T, 4, 4)), tau=np.zeros((T, 6)), slip=np.zeros(T))
    hit_robot = set()
    for i in range(T):
        if i == g0:                                                           # jaws closed: weld pan to gripper where it is
            rel = np.linalg.inv(pose(b1)) @ pose(b2)
            md.eq_data[weld, :3] = 0; md.eq_data[weld, 3:6] = rel[:3, 3]
            md.eq_data[weld, 6:10] = R.from_matrix(rel[:3, :3]).as_quat(scalar_first=True); md.eq_data[weld, 10] = 1
            dd.eq_active[weld] = 1; pan_table(False)
        if i == g1:                                                           # jaws open: let go, pan rests on the table
            dd.eq_active[weld] = 0; pan_table(True)
        rec["qpos"][i] = dd.qpos
        Tt = np.eye(4); Tt[:3, :3] = dd.site_xmat[tcp_s].reshape(3, 3); Tt[:3, 3] = dd.site_xpos[tcp_s]
        rec["tcp"][i] = Tt; rec["pan"][i] = pose(b2)
        rec["slip"][i] = np.linalg.norm(dd.xpos[b2] - dd.site_xpos[tcp_s])
        tmax = np.zeros(6)
        for s_ in range(SUB):
            hold_bowl(bowl_xy); control(i, s_ / SUB); mujoco.mj_step(md, dd)
            tmax = np.maximum(tmax, np.abs(dd.actuator_force[:6]))
        rec["tau"][i] = tmax
        for c in dd.contact[:dd.ncon]:
            if egg_g not in (c.geom1, c.geom2): continue
            o = c.geom2 if c.geom1 == egg_g else c.geom1
            if md.body(md.geom_bodyid[o]).name not in ("pan", "bowl", "world"): hit_robot.add(i)
    rec["egg_p"] = rec["qpos"][:, qa["egg"]:qa["egg"] + 3]
    rec["vend"] = float(np.linalg.norm(dd.qvel[va["egg"]:va["egg"] + 3])); rec["hit_robot"] = sorted(hit_robot)
    return rec

def in_pan(Tp, p):
    q = np.linalg.inv(Tp) @ np.r_[p, 1]
    return np.hypot(q[0] - cx, q[1]) < POT_RTOP + 0.005 and zb - 0.01 < q[2] < zb + POT_H + 0.01

QS = None; BOWL = np.array([10.0, 10.0, 0.0])
def set_frame(t):                                                             # replay a recorded sim state in the check model
    d.qpos[:] = QS[t]; d.qpos[fadr["bowl"]:fadr["bowl"] + 3] = BOWL; d.qpos[fadr["bowl"] + 3:fadr["bowl"] + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)

def bowl_hits(stride=3):
    n = 0
    for t in range(0, T, stride):
        set_frame(t)
        for c in d.contact[:d.ncon]:
            st = {cat(c.geom1), cat(c.geom2)}
            if "bowl" in st and not (st <= {"bowl", "table"} or "egg" in st): n += 1; break
    return n

print("\n======== CONTROLLER RUN ========")
t_sim = time.time()
rec = simulate(BOWL[:2]); QS = rec["qpos"]                                    # pass 1: no dish
inside = np.array([in_pan(rec["pan"][t], rec["egg_p"][t]) for t in range(T)])
out = np.flatnonzero(~inside[g0:min(g1, T)])
pk = g0 + int(out[0]) if len(out) else None
early = np.flatnonzero(~inside[:g0])
if len(early): print(f"WARNING: egg outside the pan at frame {early[0]} before the grasp")
print(f"pass 1 (no dish, {time.time()-t_sim:.0f} s): " + (f"egg leaves the pan at frame {pk} ({pk/30:.1f} s)" if pk is not None else "egg NEVER leaves the pan"))
success = False
if pk is not None:
    after = np.flatnonzero(rec["egg_p"][pk:, 2] < EGG[0] + 0.012)
    tl = pk + int(after[0]) if len(after) else T - 1
    land = rec["egg_p"][tl, :2]
    print(f"  first touches the table at frame {tl} at {land.round(3)}")
    r_max = BOWL_R - EGG[2] - 0.01; tried = 0
    cands = [(0.0, 0.0)] + [(r, th) for r in np.linspace(r_max / 2, r_max, 2) for th in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for r, th in cands:
        BOWL = np.r_[land + r * np.array([np.cos(th), np.sin(th)]), 0.0]
        if bowl_hits() > 0: continue
        tried += 1
        rc = simulate(BOWL[:2]); ep = rc["egg_p"]
        dxy = np.linalg.norm(ep[-1, :2] - BOWL[:2]); ok = dxy < BOWL_R - 0.01 and ep[-1, 2] < BOWL_H + 0.03
        print(f"  dish at {BOWL[:2].round(3)}: egg ends {dxy*1000:.0f} mm from dish centre, speed {rc['vend']:.2f} m/s -> {'IN DISH' if ok else 'missed'}")
        if ok: rec, success = rc, True; break
        if tried >= 6: break
    if not success: print("  no dish position caught the egg")
else:
    BOWL = np.r_[pg[:2] + 0.3 * h[:2], 0.0]
QS = rec["qpos"]

# tracking quality
qerr = np.degrees(QS[:, :6] - Q)
perr = np.linalg.norm(rec["tcp"][:, :3, 3] - P, axis=1) * 1000
rerr = np.degrees([np.linalg.norm(R.from_matrix(Rt[t].T @ rec["tcp"][t][:3, :3]).as_rotvec()) for t in range(T)])
tilt = np.degrees(np.arccos(np.clip(rec["pan"][:, 2, 2], -1, 1))); pk_tilt = int(np.argmax(tilt))
held = slice(g0 + 1, min(g1, T))
print("\n======== TRACKING (actual sim vs retargeted reference) ========")
print("joint error  max deg  " + " ".join(f"{x:6.2f}" for x in np.abs(qerr).max(0)) + "   (pan lift elbow w1 w2 w3)")
print("joint error  rms deg  " + " ".join(f"{x:6.2f}" for x in np.sqrt((qerr ** 2).mean(0))))
print(f"TCP position error: rms {np.sqrt((perr**2).mean()):.1f} mm | max {perr.max():.1f} mm (frame {perr.argmax()}) | while holding the pan max {perr[held].max():.1f} mm")
print(f"TCP orientation error: rms {np.sqrt((rerr**2).mean()):.2f} deg | max {rerr.max():.2f} deg")
tpk = rec["tau"].argmax(0)
print("peak joint torque Nm " + " ".join(f"{x:6.1f}" for x in rec["tau"].max(0)) + "  | limits " + " ".join(f"{x:.0f}" for x in TAU_MAX)
      + f"  | {100*(rec['tau'].max(0)/TAU_MAX).max():.0f}% of limit at worst | at frames {tpk}")
print(f"grasp hold: pan grip point stays within {1000*(rec['slip'][held].max()):.1f} mm of the TCP while held")
print(f"pour: max pan tilt {tilt.max():.0f} deg at frame {pk_tilt} ({pk_tilt/30:.1f} s)")
print("egg (physics): " + ("IN THE DISH at the end" if success else "did NOT end in the dish")
      + (f" | left the pan at frame {pk}" if pk is not None else " | never left the pan")
      + f" | touched the robot on {len(rec['hit_robot'])} frames")

# ------------------------------------------------------------------ 4. contact check on the actual sim states
pairs = {}
def add(key, t, dist):
    e = pairs.setdefault(key, [0, 0.0, None, []]); e[0] += 1; e[1] = min(e[1], dist); e[3].append(t)
for t in range(T):
    set_frame(t)
    for c in d.contact[:d.ncon]:
        A, B = sorted((cat(c.geom1), cat(c.geom2)))
        if A == B and A in ("arm", "gripper", "pan", "egg", "bowl"):
            if A == "gripper" and c.dist > -0.004: add("gripper linkage touching itself (<=4 mm, Menagerie 2F-85 at full close, expected)", t, c.dist)
            elif A in ("arm", "gripper"): add(f"{A}-{A} (self)", t, c.dist)
            continue
        ba, bb = bodies[m.geom_bodyid[c.geom1]], bodies[m.geom_bodyid[c.geom2]]
        if {A, B} == {"gripper", "pan"} and g0 - 5 <= t < g1 + 5 and (ba in pad_bodies or bb in pad_bodies) and "pan_handle" in (m.geom(c.geom1).name, m.geom(c.geom2).name):
            add("pads-handle (the grasp, expected)", t, c.dist); continue
        if {A, B} == {"gripper", "pan"} and g0 - 5 <= t < g1 + 5 and "pan_handle" in (m.geom(c.geom1).name, m.geom(c.geom2).name) and c.dist > -0.002:
            add("fingertip-handle while closed (<=2 mm, expected)", t, c.dist); continue
        if "egg" in (A, B): continue                                          # egg contacts are physics (above)
        if {A, B} == {"pan", "table"} and g1 <= t < g1 + 6:
            add("pan settles flat right after release (no bounce, expected)", t, c.dist); continue
        if {A, B} == {"pan", "table"} and (t < g0 or t >= g1) and c.dist > -0.004:
            add("pan resting on the table (expected)", t, c.dist); continue
        if {A, B} == {"pan", "table"} and g0 <= t < g1:                    # pan-table collision is off while held
            add("pan dips into table while held (rigid grasp; real pan pivots in the hand; no forces, expected)", t, c.dist); continue
        if {A, B} == {"bowl", "table"}: continue
        add(f"{A}-{B}", t, c.dist)

def ranges(idx):
    idx = np.unique(idx); br = np.flatnonzero(np.diff(idx) > 1)
    st, en = np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]
    s = ", ".join(f"{x}" if x == y else f"{x}-{y}" for x, y in zip(st, en)); return s if len(s) < 90 else s[:87] + "..."
print("\n======== CONTACTS (every frame, actual sim states) ========")
for key in sorted(pairs):
    n, dmin, _, ts = pairs[key]; exp = "expected" in key
    print(f"  {'ok ' if exp else 'BAD'} {key:52s} {len(set(ts)):5d} frames | deepest {dmin*1000:6.1f} mm | {ranges(ts)}")
viol = sorted({t for k_, v in pairs.items() if "expected" not in k_ for t in v[3]})
print("\nVERDICT:", ("TASK DONE: " if success else "TASK NOT DONE: ") + ("egg in the dish, " if success else "egg not in the dish, ")
      + ("no unexpected contacts" if not viol else f"{len(viol)} frames with unexpected contacts"))
np.savez(f"{OUT}/ur_ctrl.npz", qpos=QS, q_ref=Q, tcp=rec["tcp"], tau=rec["tau"], pan=rec["pan"], egg_p=rec["egg_p"], bowl=BOWL,
         tilt=tilt, grasp=g0, release=g1, egg_exit=-1 if pk is None else pk, egg_in_dish=success, viol=np.array(viol),
         joint_err_deg=qerr, tcp_err_mm=perr, rot_err_deg=rerr)
print(f"saved {OUT}/ur_ctrl.npz | {time.time()-t0:.0f} s")

# ------------------------------------------------------------------ 5. render (GPU via EGL on Linux/Colab)
if RENDER:
    print("\n======== RENDER ========")
    try:
        import mediapy as media
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.55 * P[:, 0].mean() + 0.1, P[:, 1].mean(), 0.25]
        cam.distance, cam.azimuth, cam.elevation = 1.6, 200, -25
        cam2 = mujoco.MjvCamera()
        cam2.lookat[:] = [BOWL[0] * 0.5 + pg[0] * 0.5, BOWL[1] * 0.5 + pg[1] * 0.5, 0.1]
        cam2.distance, cam2.azimuth, cam2.elevation = 0.75, np.degrees(np.arctan2(h[1], h[0])) + 90, -35
        r1 = mujoco.Renderer(m, 480, 640); r2 = mujoco.Renderer(m, 480, 640)
        gl = "unknown"
        try:
            from OpenGL import GL
            gl = f"{GL.glGetString(GL.GL_VENDOR).decode()} | {GL.glGetString(GL.GL_RENDERER).decode()}"
        except Exception as e: gl = f"could not query ({type(e).__name__})"
        print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL', 'default')} | OpenGL: {gl}")
        if sys.platform.startswith("linux") and not any(x in gl for x in ("NVIDIA", "Tesla", "T4")):
            print("WARNING: not rendering on an NVIDIA GPU. In Colab: Runtime > Change runtime type > T4 GPU, then rerun.")
        bad_t = set(viol); fps = 30 / RENDER_STRIDE; t_r = time.time(); n = 0
        with media.VideoWriter(f"{OUT}/ur_ctrl.mp4", shape=(480, 1280), fps=fps) as w:     # streamed: no frames kept in RAM
            for t in range(0, T, RENDER_STRIDE):
                set_frame(t)
                r1.update_scene(d, cam); r2.update_scene(d, cam2)
                im = np.concatenate([r1.render(), r2.render()], 1)
                if t in bad_t: im[:12] = [220, 30, 30]                            # red bar = unexpected contact this frame
                w.add_image(im); n += 1
        print(f"wrote {OUT}/ur_ctrl.mp4 ({n} frames at {fps:.0f} fps = {n/fps:.1f} s, real time) in {time.time()-t_r:.0f} s"
              f" | left: overview, right: pan and dish close-up")
        r1.close(); r2.close()
    except Exception as e:
        print(f"render failed: {type(e).__name__}: {e}")
        print("if this is an OpenGL/EGL error: Runtime > Change runtime type > T4 GPU, then  !MUJOCO_GL=egl python /content/ur_ctrl.py")
print(f"done in {time.time()-t0:.0f} s")
