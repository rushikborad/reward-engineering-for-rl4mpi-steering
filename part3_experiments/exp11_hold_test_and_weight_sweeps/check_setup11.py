"""Run first:  py check_setup11.py"""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
need=["mpi3d_focus_env.py","easy_3d_focus_coils.xml","experiment2_env.py","experiment8_env.py","experiment9_env.py","train_experiment11.py","hold_eval.py","merge_experiment11.py"]
miss=[f for f in need if not (os.path.exists(f) or os.path.exists(str(_ENV / f)))]
if miss: print("MISSING FILES:",miss); sys.exit(1)
for m in ("numpy","mujoco","gymnasium","stable_baselines3","torch"):
    try: __import__(m)
    except Exception: print("Missing Python package:",m,"-> py -m pip install -r requirements.txt (repository root)"); sys.exit(1)
import numpy as np
from experiment2_env import Experiment2Env
from experiment8_env import Experiment8Env
from experiment9_env import Experiment9Env
from mpi3d_focus_env import FIELD_CENTER, WORKSPACE
bad=0
for cls,kw in ((Experiment2Env,dict(constraint_case="task")),(Experiment8Env,dict(reward_type="dense")),(Experiment9Env,dict(reward_type="dense"))):
    e=cls(xml=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")),success_thresh=0.02,target=np.array([-2,-5,10])/100.0,max_steps=400,seed=0,**kw); e.set_spawn_range(0.03,0.10)
    for i in range(20):
        e.reset(seed=10000+i); bad+=np.linalg.norm(e._pos()-FIELD_CENTER)>WORKSPACE; e.step(e.action_space.sample())
print("All files found, packages installed, 3D and 2D environments run.")
print("Invalid start positions:",int(bad),"(must be 0)"); sys.exit(0 if bad==0 else 1)
