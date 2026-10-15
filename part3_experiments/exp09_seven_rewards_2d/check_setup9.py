"""Run this first:  py check_setup9.py   -- confirms the folder is complete and the 2D environment works."""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import sys, os
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
need = ["mpi3d_focus_env.py", "easy_3d_focus_coils.xml", "experiment8_env.py", "experiment9_env.py",
        "train_experiment9.py", "merge_experiment9.py"]
missing = [f for f in need if not (os.path.exists(f) or os.path.exists(str(_ENV / f)))]
if missing: print("MISSING FILES in this folder or in environment/:", missing); sys.exit(1)
for mod in ("numpy", "mujoco", "gymnasium", "stable_baselines3", "torch"):
    try: __import__(mod)
    except Exception: print("Missing Python package:", mod, "->  py -m pip install -r requirements.txt (repository root)"); sys.exit(1)
import numpy as np
from experiment9_env import Experiment9Env
from mpi3d_focus_env import FIELD_CENTER, WORKSPACE
bad = 0; off_plane = 0
for rt in Experiment9Env.VALID_REWARDS:
    env = Experiment9Env(xml=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")), reward_type=rt, success_thresh=0.02,
                         target=np.array([-2, -5, 10]) / 100.0, max_steps=400, seed=0)
    env.set_spawn_range(0.03, 0.10)
    for i in range(30):
        env.reset(seed=10000 + i); p = env._pos()
        bad += np.linalg.norm(p - FIELD_CENTER) > WORKSPACE; off_plane += abs(p[2] - 0.10) > 1e-6
        env.step(env.action_space.sample())
print("All files found, packages installed, all 7 reward types run in the 2D environment.")
print("Invalid start positions:", int(bad), "(must be 0) | starts outside the plane:", int(off_plane), "(must be 0)")
sys.exit(0 if (bad == 0 and off_plane == 0) else 1)
