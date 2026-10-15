# render_video.py — record the 200K model at the target it was TRAINED on
import numpy as np
import reach_3d_sac_run7_200k as G

# Freeze the target at the curriculum's final stage (frac 0.30, ~4 cm from centre)
center = np.array([0.0, 0.0, 0.10])
corner = np.array([0.10, 0.10, 0.10])
frac = 0.30
G.TARGET_OVERRIDE = tuple(center + frac * (corner - center))   # ~(0.03, 0.03, 0.10)

G.MIN_SPAWN_DIST = 0.07     # spawns still >= 7 cm from that target
G.SUCCESS_THRESH = 0.03

G.record(
    algo="sac", model_path="sac_3d_exp7.zip",
    episodes=12, frameskip=2, maxsteps=1000, drive_max=240.0, mode="xy",
    out_path="full_simulation_200k.mp4", combined=True,
)
print("done -> full_simulation_200k.mp4")