# render_far_7to3.py — record the TRAINED model going from >=7 cm to the target (<=3 cm)
#
# Uses YOUR trained model (sac_3d_exp7.zip). Forces every spawn to be >= 7 cm from
# the target and records episodes. Because the far range is hard, record several
# episodes so at least a few reach the 3 cm target; the successful ones are the
# clip you want.
#
# Run:
#   py render_far_7to3.py
#
# If too few succeed, lower FAR_MIN (e.g. 0.06) or use the easier target below.

import numpy as np
import reach_3d_sac_run7_200k as G

# --- Target: use the target the model was actually trained toward for the best
#     chance of success. The 200K model's curriculum ended near ~4 cm from centre.
#     Keeping the corner target (0.1,0.1,0.1) will mostly FAIL from 7 cm — this
#     model is the weak baseline. The reachable target gives real successes. ---
center = np.array([0.0, 0.0, 0.10])
corner = np.array([0.10, 0.10, 0.10])
frac   = 0.30
G.TARGET_OVERRIDE = tuple(center + frac * (corner - center))   # ~(0.03, 0.03, 0.10)

# Force spawns to be FAR: >= 7 cm from that target.
G.MIN_SPAWN_DIST = 0.07
G.SUCCESS_THRESH = 0.03

# Record many episodes; the far range is hard, so more episodes = more successes
# captured in the stitched video.
G.record(
    algo="sac",
    model_path="sac_3d_exp7.zip",
    episodes=20,           # more tries so several far runs succeed
    frameskip=2,
    maxsteps=1000,
    drive_max=240.0,
    mode="xy",
    out_path="far_7to3.mp4",
    width=640, height=480,   # fits the default framebuffer
    combined=True,
)
print("done -> far_7to3.mp4  (episodes stitched; the runs that reach <=3 cm are your successes)")