"""
PID vs RL comparison on the SAME 3D MPI FFP-following task.

Both controllers act through the identical interface: they output a commanded
Field-Free Point (the env's action, in [-1,1]^3 = FFP position / FFP_RANGE), and
the environment's magnetic gradient pulls the sphere toward that FFP. The only
difference is HOW the command is produced:

  * PID : classical 3-axis PID on the position error (target - pos).
  * RL  : a trained PPO/SAC policy (deterministic).

Everything else is identical: same env, same physics, same spawns (seeded),
same success thresholds, same episode limit. This makes the comparison fair.

Usage:
  # PID only, swept over success thresholds
  py pid_vs_rl.py --mode pid --episodes 200

  # RL only (a trained model)
  py pid_vs_rl.py --mode rl --algo sac --model mpi3d_sac --episodes 200

  # both, side by side (RL model required)
  py pid_vs_rl.py --mode both --algo sac --model mpi3d_sac --episodes 200
"""
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse
import numpy as np
import mujoco
from mpi3d_env import MPIScanner3DEnv, TARGET, FFP_RANGE, MAX_STEPS_EVAL


class PID3D:
    """Independent PID on each axis; output is a commanded FFP (metres)."""
    def __init__(self, kp=1.4, ki=0.0, kd=0.9, dt=0.004):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.i = np.zeros(3); self.prev = None
    def reset(self):
        self.i = np.zeros(3); self.prev = None
    def __call__(self, err):                     # err = target - pos  (m)
        self.i += err * self.dt
        d = np.zeros(3) if self.prev is None else (err - self.prev)/self.dt
        self.prev = err.copy()
        # PID output interpreted as a desired FFP OFFSET beyond the target, so
        # the sphere is pulled onto the target; command = target + PID(err)
        u = self.kp*err + self.ki*self.i + self.kd*d
        return u


def run_pid_episode(env, pid, spawn):
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[env._sx:env._sx+3] = spawn
    env.data.qvel[env._sx:env._sx+3] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env.prev_dist=float(np.linalg.norm(TARGET-spawn)); env.prev_action=np.zeros(3,np.float32)
    env.prev_flux=0.0; env.ffp=np.zeros(3); env.steps=0
    pid.reset()
    obs = env._obs(0.0, np.zeros(3))
    min_dist = env.prev_dist
    done=False
    while not done:
        pos = env.data.qpos[env._sx:env._sx+3]
        err = TARGET - pos
        ffp_cmd = TARGET + pid(err)                       # desired FFP (m)
        action = np.clip(ffp_cmd/FFP_RANGE, -1, 1).astype(np.float32)
        obs, r, term, trunc, info = env.step(action)
        min_dist = min(min_dist, info["dist"])
        # keep going past the 2 cm success stop so tighter thresholds can be
        # scored fairly; only stop on timeout or out-of-bounds
        done = trunc or info["oob"]
    return min_dist, info


def run_rl_episode(env, model, spawn):
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[env._sx:env._sx+3] = spawn
    env.data.qvel[env._sx:env._sx+3] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env.prev_dist=float(np.linalg.norm(TARGET-spawn)); env.prev_action=np.zeros(3,np.float32)
    env.prev_flux=0.0; env.ffp=np.zeros(3); env.steps=0
    obs = env._obs(0.0, np.zeros(3))
    min_dist = env.prev_dist; done=False
    while not done:
        a,_ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        min_dist = min(min_dist, info["dist"])
        # keep going past the 2 cm success stop so tighter thresholds can be
        # scored fairly; only stop on timeout or out-of-bounds
        done = trunc or info["oob"]
    return min_dist, info


def spawn_list(n, seed):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(n):
        v=rng.normal(size=3); v/=np.linalg.norm(v)
        d=rng.uniform(0.07,0.14)
        out.append(np.clip(TARGET+v*d,-0.16,0.16))
    return out


def score(mins, infos, thresholds_cm=(2.0,1.0,0.5)):
    mins=np.array(mins)
    oob=np.mean([i["oob"] for i in infos])*100
    row={"mean_closest_cm":float(np.mean(mins)*100), "oob_pct":oob}
    for t in thresholds_cm: row[f"@{t}cm"]=float(np.mean(mins<t/100)*100)
    return row


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["pid","rl","both"],default="both")
    ap.add_argument("--algo",choices=["ppo","sac"],default="sac")
    ap.add_argument("--model",default=None)
    ap.add_argument("--episodes",type=int,default=200)
    ap.add_argument("--seed",type=int,default=4242)
    ap.add_argument("--kp",type=float,default=1.4)
    ap.add_argument("--ki",type=float,default=0.0)
    ap.add_argument("--kd",type=float,default=0.9)
    ap.add_argument("--xml",default=str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_from2d.xml"),
                    help="scene file: easy_3d_from2d.xml (with table) or easy_3d_clean.xml (no obstruction)")
    args=ap.parse_args()

    spawns=spawn_list(args.episodes, args.seed)   # SAME spawns for both
    env=MPIScanner3DEnv(xml=args.xml, max_steps=MAX_STEPS_EVAL, seed=0)
    dt=env.model.opt.timestep*env.frame_skip

    results={}
    if args.mode in ("pid","both"):
        pid=PID3D(args.kp,args.ki,args.kd,dt)
        mins=[]; infos=[]
        for sp in spawns:
            md,info=run_pid_episode(env,pid,sp); mins.append(md); infos.append(info)
        results["PID"]=score(mins,infos)
    if args.mode in ("rl","both"):
        from stable_baselines3 import PPO, SAC
        name=args.model or f"mpi3d_{args.algo}"
        model=(PPO if args.algo=="ppo" else SAC).load(name)
        mins=[]; infos=[]
        for sp in spawns:
            md,info=run_rl_episode(env,model,sp); mins.append(md); infos.append(info)
        results[f"RL-{args.algo.upper()}"]=score(mins,infos)

    # print comparison table
    cols=["@2.0cm","@1.0cm","@0.5cm","mean_closest_cm","oob_pct"]
    hdr=f"{'controller':>12} | "+" | ".join(f"{c:>15}" for c in cols)
    print(hdr); print("-"*len(hdr))
    for name,row in results.items():
        line=f"{name:>12} | "
        line+=" | ".join(f"{row[c]:>14.1f}"+("%" if c!='mean_closest_cm' else " ") for c in cols)
        print(line)
    print(f"\n(episodes={args.episodes}, same seeded spawns, 7-14 cm, max_steps={MAX_STEPS_EVAL})")


if __name__=="__main__":
    main()