import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import numpy as np, mpi3d_env as E
from stable_baselines3 import SAC
env = E.MPIScanner3DEnv(xml=str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_clean.xml"), max_steps=500, seed=0)
m = SAC.load('mpi3d_sac')
o,_ = env.reset(); done=False; md=9
while not done:
    a,_ = m.predict(o, deterministic=True)
    o,r,t1,t2,info = env.step(a)
    md = min(md, info['dist'])
    done = t1 or t2
print(f"closest this episode: {md*100:.2f} cm, terminated at dist {info['dist']*100:.2f} cm")
print(f"env success_thresh = {env.success_thresh*100:.1f} cm")