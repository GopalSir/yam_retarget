# YAM bimanual demos → UR10e (MuJoCo)

The YAM task `transfer_filtered` ("Transfer the egg from the pan into the bowl", episode 0) retargeted to a UR10e with a Robotiq 2F-85 gripper. The arm runs under its own position servos, and the egg is simulated with real physics.



https://github.com/user-attachments/assets/21ab5c17-aac6-4df9-b267-2373c4f209d3



*Left: real YAM demo. Right: UR10e in simulation, same episode, frame-synced.*




https://github.com/user-attachments/assets/a6c52a21-8857-4c58-a7f8-eba7811f8976

*Simulated UR10 driven by the trained policy on test episode 90 (a demo it never saw during training). *





## Results (episode 0)
- Tool-tip tracking error 1.2 mm RMS (3.6 mm max). Joint torques at most 50% of UR10e limits.
- The egg leaves the pan at 34 s and ends in the dish. No unexpected collisions.

## Run (Colab)
Setup (once):
```
!pip install -q huggingface_hub pyarrow pandas numpy scipy mujoco mediapy
!git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git /content/menagerie
!cd /content/menagerie && git sparse-checkout set universal_robots_ur10e robotiq_2f85
```
Then:
```
!python kin_check.py                   # retarget the demo + IK for the UR10e (downloads the dataset)
!MUJOCO_GL=egl python ur_ctrl.py       # controller-driven simulation + video (GPU render)
# Policy: open yam_smolvla_colab_2.ipynb in Colab with a GPU and click Run all (trains the policy, then runs the UR10 with it)
```

## Stretch: in progress
`train_policy.py` trains an ACT-style policy on the YAM demos and exports its actions to the same UR10e pipeline. The full training run is under way; results will be added here.

Full report: YAM to UR10e Retargeting Report.pdf
