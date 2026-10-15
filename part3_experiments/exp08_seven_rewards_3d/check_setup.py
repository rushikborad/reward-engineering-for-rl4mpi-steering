"""Run this first:  py check_setup.py   -- confirms the folder is complete and the environment works."""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import sys, os
need = ["mpi3d_focus_env.py", "easy_3d_focus_coils.xml", "experiment8_env.py",
        "train_experiment8.py", "merge_experiment8.py"]
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
missing = [f for f in need if not (os.path.exists(f) or os.path.exists(str(_ENV / f)))]
if missing:
    print("MISSING FILES in this folder or in environment/:", missing); sys.exit(1)
for mod in ("numpy", "mujoco", "gymnasium", "stable_baselines3", "torch"):
    try: __import__(mod)
    except Exception as e: print("Missing Python package:", mod, "->  py -m pip install -r requirements.txt (repository root)"); sys.exit(1)
import numpy as np
from experiment8_env import Experiment8Env
from mpi3d_focus_env import FIELD_CENTER, WORKSPACE
bad = 0
for rt in Experiment8Env.VALID_REWARDS:
    env = Experiment8Env(xml=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")), reward_type=rt, success_thresh=0.02,
                         target=np.array([-2, -5, 10]) / 100.0, max_steps=400, seed=0)
    env.set_spawn_range(0.03, 0.10)
    for i in range(30):
        env.reset(seed=10000 + i)
        bad += np.linalg.norm(env._pos() - FIELD_CENTER) > WORKSPACE
        env.step(env.action_space.sample())
print("All files found, packages installed, all 7 reward types run.")
print("Invalid start positions:", int(bad), "(must be 0)")
sys.exit(0 if bad == 0 else 1)
