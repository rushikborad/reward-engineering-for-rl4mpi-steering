
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse, numpy as np
from collections import deque
from mpi3d_env import (MPIScanner3DEnv, make_env, TARGET,
                       MAX_STEPS_EVAL, TARGET_THRESH)


# --------------------------------------------------------------- TB callback
from stable_baselines3.common.callbacks import BaseCallback

class TBReportCallback(BaseCallback):
    """Logs MPI-specific metrics to TensorBoard and prints a periodic summary."""
    def __init__(self, print_every=5000, verbose=0):
        super().__init__(verbose)
        self.print_every = print_every
        self.succ = deque(maxlen=50)   # 1/0 success per finished episode
        self.oob  = deque(maxlen=50)   # 1/0 oob per finished episode
        self.finaldist = deque(maxlen=50)
        self.urx = deque(maxlen=2000)
        self._next_print = print_every

    def _on_step(self) -> bool:
        # collect per-env infos
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        obs   = self.locals.get("new_obs", None)
        for i, info in enumerate(infos):
            if "dist" in info:
                # u_rx is obs index 12 (pos3 vel3 ffp3 to_t3 u_rx1 ffpcmd3)
                if obs is not None:
                    try: self.urx.append(abs(float(obs[i][12])))
                    except Exception: pass
            if i < len(dones) and dones[i]:
                self.succ.append(1 if info.get("success") else 0)
                self.oob.append(1 if info.get("oob") else 0)
                self.finaldist.append(info.get("dist", np.nan))

        # log to TensorBoard every step (cheap scalars)
        if len(self.succ):
            self.logger.record("custom/success_rate_50", float(np.mean(self.succ)))
            self.logger.record("custom/oob_rate_50", float(np.mean(self.oob)))
        if len(self.finaldist):
            self.logger.record("custom/dist_to_target", float(np.nanmean(self.finaldist)))
        if len(self.urx):
            self.logger.record("custom/u_rx", float(np.mean(self.urx)))

        # periodic stdout summary
        if self.num_timesteps >= self._next_print:
            self._next_print += self.print_every
            sr = 100*np.mean(self.succ) if self.succ else 0.0
            md = np.nanmean(self.finaldist) if self.finaldist else float("nan")
            print(f"[{self.num_timesteps:>7} steps]  success_50={sr:5.1f}%   "
                  f"mean_final_dist={md:.4f} m   ep_done={len(self.succ)}", flush=True)
        return True


# --------------------------------------------------------------- evaluation
def evaluate(model, episodes=150, seed=1000, success_thresh=TARGET_THRESH):
    env=MPIScanner3DEnv(max_steps=MAX_STEPS_EVAL, success_thresh=success_thresh, seed=seed)
    succ=oob=0; dists=[]
    for _ in range(episodes):
        obs,_=env.reset(); done=False; info={"success":False,"oob":False,"dist":9}
        while not done:
            a,_=model.predict(obs,deterministic=True)
            obs,r,term,trunc,info=env.step(a); done=term or trunc
        succ+=int(info["success"]); oob+=int(info["oob"]); dists.append(info["dist"])
    return succ/episodes, oob, float(np.mean(dists))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--algo",choices=["ppo","sac"],default="ppo")
    ap.add_argument("--steps",type=int,default=200000)
    ap.add_argument("--n-envs",type=int,default=4)
    ap.add_argument("--model",default=None)
    ap.add_argument("--eval-only",action="store_true")
    ap.add_argument("--eval-episodes",type=int,default=150)
    ap.add_argument("--success-cm",type=float,default=2.0)
    ap.add_argument("--logdir",default="tb_logs")
    ap.add_argument("--seed",type=int,default=0)
    args=ap.parse_args()

    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    name=args.model or f"mpi3d_{args.algo}"
    thr=args.success_cm/100.0

    if args.eval_only:
        model=(PPO if args.algo=="ppo" else SAC).load(name)
        sr,oob,md=evaluate(model,args.eval_episodes,success_thresh=thr)
        print(f"[eval @{args.success_cm}cm] success {sr*100:.1f}%  oob {oob}  mean_dist {md:.4f} m")
        return

    run_name = f"{args.algo}_{int(args.success_cm*10)}mm"

    if args.algo=="ppo":
        venv=(SubprocVecEnv([make_env(seed=args.seed+i,success_thresh=thr)
                             for i in range(args.n_envs)])
              if args.n_envs>1 else DummyVecEnv([make_env(args.seed,success_thresh=thr)]))
        model=PPO("MlpPolicy",venv,verbose=1,n_steps=1024,batch_size=256,
                  gae_lambda=0.95,gamma=0.99,ent_coef=0.0,vf_coef=1.0,
                  learning_rate=3e-4,policy_kwargs=dict(net_arch=[128,128]),
                  tensorboard_log=args.logdir, seed=args.seed)
    else:
        env=MPIScanner3DEnv(success_thresh=thr,seed=args.seed)
        model=SAC("MlpPolicy",env,verbose=1,buffer_size=200000,batch_size=256,
                  gamma=0.99,tau=0.005,learning_rate=3e-4,learning_starts=2000,
                  ent_coef="auto",policy_kwargs=dict(net_arch=[256,256]),
                  tensorboard_log=args.logdir, seed=args.seed)

    model.learn(total_timesteps=args.steps, progress_bar=False,
                tb_log_name=run_name, callback=TBReportCallback())
    model.save(name); print(f"saved {name}.zip", flush=True)
    print(f"TensorBoard logs in ./{args.logdir}/  (run: tensorboard --logdir {args.logdir})", flush=True)

    sr,oob,md=evaluate(model,args.eval_episodes,success_thresh=thr)
    print(f"[eval @{args.success_cm}cm] success {sr*100:.1f}%  oob {oob}  mean_dist {md:.4f} m", flush=True)


if __name__=="__main__":
    main()