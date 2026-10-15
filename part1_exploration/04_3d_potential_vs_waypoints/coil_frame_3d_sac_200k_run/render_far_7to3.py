import numpy as np
import reach_3d_sac_run7_200k as G

center = np.array([0.0, 0.0, 0.10])
corner = np.array([0.10, 0.10, 0.10])
frac   = 0.30
G.TARGET_OVERRIDE = tuple(center + frac * (corner - center))

G.MIN_SPAWN_DIST = 0.07
G.SUCCESS_THRESH = 0.03

G.record(
    algo="sac",
    model_path="sac_3d_exp7.zip",
    episodes=20,
    frameskip=2,
    maxsteps=1000,
    drive_max=240.0,
    mode="xy",
    out_path="far_7to3.mp4",
    width=640, height=480,
    combined=True,
)
print("done -> far_7to3.mp4  (episodes stitched; the runs that reach <=3 cm are your successes)")
