"""kin_check.py (v2): pure-kinematics retarget of one YAM arm onto a UR10e, then check + render.

Mapping (verified against the YAM model, see notes at the bottom):
  * YAM `state_eef_absolute` is the tool centre point (TCP), 0.1347 m out along the approach axis,
    expressed in that arm's own base frame. EEF z = approach axis.
  * Orientation: ABSOLUTE. UR tool orientation = YAM EEF orientation (approach axis -> UR tool z).
    (v1 used "rotation since frame 0 applied to a tool-down pose", which was ~90 deg off because the
    YAM gripper starts pointing horizontally forward, not down.)
  * Position: z kept as recorded (table at z=0 under both bases), x/y shifted so the episode's
    target centroid sits at CENTER_XY in the UR workspace. No scaling.
  * UR TCP = Robotiq 2F-85 pinch point, 0.1558 m beyond the flange.
  * IK branch: solved first at the hardest frame (largest rotation from frame 0), then tracked
    forward and backward, so the arm doesn't wander into a joint limit mid-episode.

No physics anywhere. Run in Colab as its own process so the GL backend is set before mujoco loads:
    !MUJOCO_GL=egl python /content/kin_check.py
"""
import os, sys, glob, time
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, pandas as pd, mujoco
from scipy.spatial.transform import Rotation as R

# ------------------------------------------------------------------ config
EPISODE    = int(os.environ.get("EPISODE", 0))
ARM        = os.environ.get("ARM", "right")            # "left" or "right"
REPO       = "shailes-h/yam_bimanual_manipulation"
TASK_DIR   = "transfer_filtered"
PARQUET    = os.environ.get("PARQUET", "")             # set to a local parquet to skip the download
MENAGERIE  = os.environ.get("MENAGERIE", "/content/menagerie")
OUT        = os.environ.get("OUT", "/content")
TCP        = 0.1558      # Robotiq 2F-85 pinch point from flange (Menagerie 2f85.xml: 0.007 + 0.0038 + 0.145)
FLANGE_FIX = 0.0         # Menagerie flange is 16.55 mm short of the real UR10e tool0 (0.100 vs 0.11655 m).
                         # Keep 0 for the Menagerie sim; set 0.01655 when commanding a real UR10e's tool0.
CENTER_XY  = (0.71, -0.08)
RENDER     = os.environ.get("RENDER", "1") == "1"
RENDER_STRIDE = int(os.environ.get("RENDER_STRIDE", 1))  # 3 = render every 3rd frame (faster on CPU)
GIF_STRIDE = 3           # of rendered frames -> 10 fps real-time GIF when RENDER_STRIDE == 1

# ------------------------------------------------------------------ data
t0 = time.time()
if not PARQUET:
    from huggingface_hub import snapshot_download
    local = snapshot_download(REPO, repo_type="dataset", local_dir=f"{OUT}/yam_traj",
                              allow_patterns=[f"{TASK_DIR}/data/**/*.parquet"])
    PARQUET = sorted(glob.glob(f"{local}/{TASK_DIR}/data/**/*.parquet", recursive=True))[0]
df = pd.read_parquet(PARQUET)
df = df[df.episode_index == EPISODE].sort_values("frame_index")
if df.empty: sys.exit(f"episode {EPISODE} not in {PARQUET}")
o = 8 if ARM == "right" else 0
E = np.stack(df["observation.state_eef_absolute"].values)[:, o:o + 8]
p_y, Ry, grip = E[:, :3], R.from_quat(E[:, [4, 5, 6, 3]]), E[:, 7]      # data is w-first
T = len(E)
closed = grip < 0.5 * (grip.min() + grip.max())                          # low value = closed

print("======== TARGETS ========")
print(f"episode {EPISODE}: {T} frames ({T/30:.1f} s) | arm {ARM.upper()} | UR TCP {TCP} m (+{FLANGE_FIX} flange fix)")
app0 = Ry[0].as_matrix()[:, 2]
print(f"YAM approach axis at frame 0 {np.round(app0, 2)} -> {np.degrees(np.arccos(np.clip(-app0[2], -1, 1))):.0f} deg from straight down")
off = np.r_[CENTER_XY[0] - p_y[:, 0].mean(), CENTER_XY[1] - p_y[:, 1].mean(), 0.0]
p_t, R_t = p_y + off, Ry
print(f"TCP target x {p_t[:,0].min():.3f}..{p_t[:,0].max():.3f} | y {p_t[:,1].min():.3f}..{p_t[:,1].max():.3f} | z {p_t[:,2].min():.3f}..{p_t[:,2].max():.3f} m")
ev = np.flatnonzero(np.diff(closed.astype(int)))
print("gripper events (frame: close/open):", ", ".join(f"{i+1}:{'close' if closed[i+1] else 'open'}" for i in ev) or "none")

# ------------------------------------------------------------------ model: UR10e + table + TCP site
spec = mujoco.MjSpec.from_file(f"{MENAGERIE}/universal_robots_ur10e/ur10e.xml")
spec.worldbody.add_light(pos=[0.5, 0, 2.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1],
                        pos=[0, 0, -0.0005], rgba=[0.55, 0.5, 0.45, 1])
w3 = spec.body("wrist_3_link")
flange_y = 0.1 + FLANGE_FIX
w3.add_site(name="flange", pos=[0, flange_y, 0], quat=[-1, 1, 0, 0])
w3.add_site(name="tcp", pos=[0, flange_y + TCP, 0], quat=[-1, 1, 0, 0])   # same axes as attachment_site
m = spec.compile(); d = mujoco.MjData(m)
sid, fid = m.site("tcp").id, m.site("flange").id
tbl, base_b = m.geom("table").id, m.body("base").id
lo, hi = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
lim = m.jnt_limited[:6].astype(bool)
VMAX = np.array([2.09, 2.09, 3.14, 3.14, 3.14, 3.14])

def ik(q, p, Rt, iters=60):
    for _ in range(iters):
        d.qpos[:6] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        ep = p - d.site_xpos[sid]
        er = (Rt * R.from_matrix(d.site_xmat[sid].reshape(3, 3)).inv()).as_rotvec()
        if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3: break
        Jp = np.zeros((3, m.nv)); Jr = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, Jp, Jr, sid)
        J = np.vstack([Jp, Jr])[:, :6]
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[ep, er])
        q = np.where(lim, np.clip(q, lo, hi), q)
    return q, np.linalg.norm(ep) * 1000, np.degrees(np.linalg.norm(er))

def contacts(q):
    """(table contacts, self contacts, deepest table penetration m, self pairs)."""
    d.qpos[:6] = q; mujoco.mj_forward(m, d); nt = ns = 0; deep = 0.0; pairs = set()
    for c in d.contact[:d.ncon]:
        if tbl in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == tbl else c.geom1
            if m.geom_bodyid[other] not in (0, base_b): nt += 1; deep = min(deep, c.dist)
        else:
            ns += 1; pairs.add(tuple(sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name))))
    return nt, ns, deep, pairs

def track(pivot, qp):
    Q = np.zeros((T, 6)); PE = np.zeros(T); RE = np.zeros(T)
    Q[pivot], PE[pivot], RE[pivot] = ik(qp, p_t[pivot], R_t[pivot], 300)
    for rng_ in (range(pivot + 1, T), range(pivot - 1, -1, -1)):
        q = Q[pivot].copy()
        for t in rng_:
            q, PE[t], RE[t] = ik(q, p_t[t], R_t[t]); Q[t] = q
    return Q, PE, RE

# ------------------------------------------------------------------ IK: choose branch at hard frames, track
print("\n======== IK ========")
rot_from0 = (R_t * R_t[0].inv()).magnitude()
pivots = sorted({int(np.argmax(rot_from0)), 0})
print(f"pivot frames tried: {pivots} (largest rotation from frame 0 is {np.degrees(rot_from0.max()):.0f} deg at frame {pivots[-1] if pivots[-1] else pivots[0]})")
best = None
for pv in pivots:
    cands = []
    for s in range(60):
        q0 = np.random.default_rng(1000 * pv + s).uniform(-np.pi, np.pi, 6)
        q, pe, re = ik(q0, p_t[pv], R_t[pv], 300)
        if pe < 1 and re < 0.5 and sum(contacts(q)[:2]) == 0:
            q = np.where(lim, q, (q + np.pi) % (2 * np.pi) - np.pi)
            if not any(np.allclose(q, c, atol=0.2) for c in cands): cands.append(q)
    for c in cands:
        Q, PE, RE = track(pv, c)
        bad = int(((PE > 2) | (RE > 1)).sum())
        hits = sum(sum(contacts(Q[t])[:2]) > 0 for t in range(0, T, 5))
        marg = np.degrees(np.min(np.minimum(Q - lo, hi - Q)[:, lim])) if lim.any() else 180.0
        jump = np.degrees(np.abs(np.diff(Q, axis=0)).max())
        elb = []                                              # elbow height above the shoulder: + = elbow-up
        for t in range(0, T, 25):
            d.qpos[:6] = Q[t]; mujoco.mj_kinematics(m, d)
            elb.append(d.xpos[m.body("forearm_link").id][2] - d.xpos[m.body("upper_arm_link").id][2])
        elb = float(np.min(elb))
        print(f"  pivot {pv:4d} branch {np.round(np.degrees(c)).astype(int)} -> unreached {bad:4d} | contact frames (1/5 sampled) {hits:3d} | limit margin {marg:4.0f} deg | max jump {jump:.1f} deg | min elbow height {elb:+.2f} m")
        key = (bad, hits, jump > 10, marg < 15, elb < 0, -elb)
        if best is None or key < best[0]: best = (key, Q, PE, RE, pv)
if best is None: sys.exit("no clean IK solution at any pivot frame: check CENTER_XY / TCP")
_, Q, PE, RE, pv = best
shift = 2 * np.pi * np.round(Q[0] / (2 * np.pi))          # same pose, angles nearest zero (e.g. 228 deg -> -132 deg)
if np.all((Q - shift >= lo) & (Q - shift <= hi)): Q = Q - shift
print(f"chosen: pivot {pv}, q at frame 0 (deg) {np.round(np.degrees(Q[0]), 1)}")

# ------------------------------------------------------------------ checks on every frame
print("\n======== KINEMATIC CHECK ========")
def ranges(idx):
    if len(idx) == 0: return "none"
    br = np.flatnonzero(np.diff(idx) > 1); st = np.r_[idx[0], idx[br + 1]]; en = np.r_[idx[br], idx[-1]]
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in zip(st, en))
C = [contacts(q) for q in Q]
tab = np.array([c[0] > 0 for c in C]); slf = np.array([c[1] > 0 for c in C])
pairs = set().union(*[c[3] for c in C])
svmin = np.zeros(T)
for t in range(T):
    d.qpos[:6] = Q[t]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    Jp = np.zeros((3, m.nv)); Jr = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, Jp, Jr, sid)
    svmin[t] = np.linalg.svd(np.vstack([Jp, Jr])[:, :6], compute_uv=False)[-1]
unr = np.flatnonzero((PE > 2) | (RE > 1))
marg_t = np.minimum(Q - lo, hi - Q)[:, lim].min(1) if lim.any() else np.full(T, np.pi)
V = np.gradient(Q, 1 / 30, axis=0); A = np.gradient(V, 1 / 30, axis=0)
jumps = np.degrees(np.abs(np.diff(Q, axis=0)).max(1))
print(f"IK reach: pos err mean {PE.mean():.2f} | p95 {np.percentile(PE,95):.2f} | max {PE.max():.2f} mm | rot err mean {RE.mean():.3f} | max {RE.max():.3f} deg")
print(f"  frames not reached (>2 mm or >1 deg): {len(unr)}/{T} at {ranges(unr)}")
print(f"collisions: table {tab.sum()}/{T} at {ranges(np.flatnonzero(tab))} (deepest {min(c[2] for c in C)*1000:.0f} mm) | self {slf.sum()}/{T} {sorted(pairs) if pairs else ''}")
print(f"joint-limit margin (limited joints): min {np.degrees(marg_t.min()):.0f} deg at frame {marg_t.argmin()}")
print(f"singularity: Jacobian min singular value min {svmin.min():.3f} at frame {svmin.argmin()} | frames below 0.02: {(svmin < 0.02).sum()}")
print(f"joint speed peak (rad/s) {np.round(np.abs(V).max(0), 2)} vs limits {VMAX} | over limit: {(np.abs(V) > VMAX).any(1).sum()} frames")
print(f"joint accel peak (rad/s^2) {np.round(np.abs(A).max(0), 2)}")
print(f"largest frame-to-frame joint jump {jumps.max():.1f} deg at frame {jumps.argmax()} | jumps >5 deg: {(jumps > 5).sum()}")
fail = np.zeros(T, bool); fail[unr] = True; fail |= tab | slf | (svmin < 0.02) | (np.abs(V) > VMAX).any(1)
ok = not fail.any() and (jumps <= 5).all()
print("\nVERDICT:", "all poses reachable, collision-free, within limits" if ok else f"{fail.sum()} frames fail a check (see above)")
np.savez(f"{OUT}/kin_check.npz", q=Q, p_tgt=p_t, q_tgt_wxyz=E[:, 3:7], grip=grip, closed=closed,
         pos_err_mm=PE, rot_err_deg=RE, fail=fail, offset=off, tcp=TCP)
print(f"saved {OUT}/kin_check.npz | {time.time()-t0:.0f} s so far")

# ------------------------------------------------------------------ render (visual only)
if RENDER:
    print("\n======== RENDER ========")
    try:
        import mediapy as media
        from PIL import Image
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.5 * p_t[:, 0].mean(), 0.5 * p_t[:, 1].mean(), 0.3]
        cam.distance, cam.azimuth, cam.elevation = 1.9, 210, -22
        renderer = mujoco.Renderer(m, 480, 640)
        def add(scene, typ, size, pos, mat, rgba):
            if scene.ngeom >= scene.maxgeom: return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float), np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
            scene.ngeom += 1
        def seg(scene, a, b, w, rgba):
            if scene.ngeom >= scene.maxgeom: return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(a, float), np.asarray(b, float)); scene.ngeom += 1
        path = p_t[::15]; frames = []
        for t in range(0, T, RENDER_STRIDE):
            d.qpos[:6] = Q[t]; mujoco.mj_forward(m, d)
            renderer.update_scene(d, cam); sc = renderer.scene
            for a, b in zip(path[:-1], path[1:]): seg(sc, a, b, 0.002, [0.3, 0.5, 1, 0.35])
            fl, tc = d.site_xpos[fid], d.site_xpos[sid]
            seg(sc, fl, tc, 0.012, [0.5, 0.5, 0.5, 1])                                  # virtual gripper
            Rm = d.site_xmat[sid].reshape(3, 3)
            seg(sc, tc + 0.035 * Rm[:, 0], tc - 0.035 * Rm[:, 0], 0.006, [0.25, 0.25, 0.25, 1])   # jaw axis
            col = [1, 0.1, 0.1, 1] if fail[t] else ([1, 0.55, 0, 1] if closed[t] else [0.1, 0.85, 0.2, 1])
            add(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0], p_t[t], np.eye(3), col)
            frames.append(renderer.render())
        fps = 30 / RENDER_STRIDE
        gif = [Image.fromarray(f) for f in frames[::GIF_STRIDE]]
        gif[0].save(f"{OUT}/kin_replay.gif", save_all=True, append_images=gif[1:],
                    duration=int(1000 * GIF_STRIDE / fps), loop=0)
        print(f"wrote {OUT}/kin_replay.gif ({len(gif)} frames, real time)")
        try:
            media.write_video(f"{OUT}/kin_replay.mp4", frames, fps=fps)
            print(f"wrote {OUT}/kin_replay.mp4 ({fps:.0f} fps, real time)")
        except Exception as e:
            print(f"mp4 skipped ({e})")
        renderer.close()
        print("grey stick = gripper (flange to TCP), dark bar = jaw axis | ball = YAM target: green open, orange closed, red = failed check")
    except Exception as e:
        print(f"render failed: {type(e).__name__}: {e}")
        print("if this is an OpenGL error, mujoco was imported earlier in this kernel. Run instead:  !MUJOCO_GL=egl python /content/kin_check.py")
print(f"done in {time.time()-t0:.0f} s")

# Notes (from checking the downloaded models against the data):
#  - i2rt yam.xml FK of state_joint_angles reproduces state_eef_absolute to 0.001 mm / 0.000 deg for both
#    arms: EEF = gripper-mount frame rotated +90 deg about z, then 0.1347 m along z. Each arm is in its own base frame.
#  - Menagerie ur10e.xml matches the official UR10e DH to 0.008 deg, but its flange (attachment_site) is
#    16.55 mm short of the real tool0 (d6 0.100 vs 0.11655 m). See FLANGE_FIX.
