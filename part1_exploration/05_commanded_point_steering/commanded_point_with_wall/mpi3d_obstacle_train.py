"""
Train an RL agent on the OBSTACLE env (mpi3d_obstacle_env), where a straight-
line PID fails and RL must learn to route over the wall gap.

TensorBoard scalars: success_rate_50, dist_to_target, oob_rate_50, wall_pen_50,
plus all SB3 built-ins.

Train:
  py mpi3d_obstacle_train.py --algo sac --steps 250000 --success-cm 1
Evaluate a saved model:
  py mpi3d_obstacle_train.py --eval-only --algo sac --model mpi3d_obstacle_sac --success-cm 1
TensorBoard:
  tensorboard --logdir tb_obstacle
"""
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse, numpy as np
from collections import deque
from mpi3d_obstacle_env import MPIScannerObstacleEnv, make_obstacle_env, TARGET
from stable_baselines3.common.callbacks import BaseCallback

MAX_STEPS_EVAL = 500


class TBCB(BaseCallback):
    def __init__(self, print_every=5000):
        super().__init__(0); self.print_every=print_every; self._next=print_every
        self.succ=deque(maxlen=50); self.oob=deque(maxlen=50)
        self.fd=deque(maxlen=50); self.wp=deque(maxlen=50)
    def _on_step(self):
        for i,info in enumerate(self.locals.get("infos",[])):
            if self.locals.get("dones",[False]*99)[i]:
                self.succ.append(1 if info.get("success") else 0)
                self.oob.append(1 if info.get("oob") else 0)
                self.fd.append(info.get("dist",np.nan))
                self.wp.append(info.get("wall_pen",0.0))
        if self.succ:
            self.logger.record("custom/success_rate_50",float(np.mean(self.succ)))
            self.logger.record("custom/oob_rate_50",float(np.mean(self.oob)))
            self.logger.record("custom/dist_to_target",float(np.nanmean(self.fd)))
            self.logger.record("custom/wall_pen_50",float(np.mean(self.wp)))
        if self.num_timesteps>=self._next:
            self._next+=self.print_every
            sr=100*np.mean(self.succ) if self.succ else 0
            md=np.nanmean(self.fd) if self.fd else float('nan')
            print(f"[{self.num_timesteps:>7}] success_50={sr:5.1f}%  dist={md:.4f}m  ep={len(self.succ)}",flush=True)
        return True


def evaluate(model, episodes=150, seed=1000, success_thresh=0.02):
    env=MPIScannerObstacleEnv(max_steps=MAX_STEPS_EVAL, success_thresh=success_thresh, seed=seed)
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
    ap.add_argument("--algo",choices=["ppo","sac"],default="sac")
    ap.add_argument("--steps",type=int,default=250000)
    ap.add_argument("--n-envs",type=int,default=4)
    ap.add_argument("--model",default=None)
    ap.add_argument("--eval-only",action="store_true")
    ap.add_argument("--eval-episodes",type=int,default=150)
    ap.add_argument("--success-cm",type=float,default=2.0)
    ap.add_argument("--logdir",default="tb_obstacle")
    ap.add_argument("--seed",type=int,default=0)
    args=ap.parse_args()

    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    name=args.model or f"mpi3d_obstacle_{args.algo}"
    thr=args.success_cm/100.0

    if args.eval_only:
        model=(PPO if args.algo=="ppo" else SAC).load(name)
        sr,oob,md=evaluate(model,args.eval_episodes,success_thresh=thr)
        print(f"[eval @{args.success_cm}cm] success {sr*100:.1f}%  oob {oob}  mean_dist {md:.4f} m")
        return

    run=f"{args.algo}_{int(args.success_cm*10)}mm"
    if args.algo=="ppo":
        venv=(SubprocVecEnv([make_obstacle_env(args.seed+i,300,thr) for i in range(args.n_envs)])
              if args.n_envs>1 else DummyVecEnv([make_obstacle_env(args.seed,300,thr)]))
        model=PPO("MlpPolicy",venv,verbose=1,n_steps=1024,batch_size=256,gae_lambda=0.95,
                  gamma=0.99,ent_coef=0.0,vf_coef=1.0,learning_rate=3e-4,
                  policy_kwargs=dict(net_arch=[128,128]),tensorboard_log=args.logdir,seed=args.seed)
    else:
        env=MPIScannerObstacleEnv(max_steps=300,success_thresh=thr,seed=args.seed)
        model=SAC("MlpPolicy",env,verbose=1,buffer_size=300000,batch_size=256,gamma=0.99,
                  tau=0.005,learning_rate=3e-4,learning_starts=2000,ent_coef="auto",
                  policy_kwargs=dict(net_arch=[256,256]),tensorboard_log=args.logdir,seed=args.seed)

    model.learn(total_timesteps=args.steps,progress_bar=False,tb_log_name=run,callback=TBCB())
    model.save(name); print(f"saved {name}.zip",flush=True)
    sr,oob,md=evaluate(model,args.eval_episodes,success_thresh=thr)
    print(f"[eval @{args.success_cm}cm] success {sr*100:.1f}%  oob {oob}  mean_dist {md:.4f} m",flush=True)


if __name__=="__main__":
    main()