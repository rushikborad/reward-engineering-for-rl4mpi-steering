"""
Train an RL agent on the visible book-based focus-field MuJoCo environment.

The focus coils extend the reachable range far beyond drive-only (~5 cm -> ~15 cm),
so targets can be placed much farther out. A success-gated curriculum grows the
spawn distance as the agent succeeds.

Train and automatically create an MP4:
  py train_focus_sac.py --algo sac --steps 200000 --curriculum
Evaluate:
  py train_focus_sac.py --eval-only --algo sac --model mpi3d_focus_sac.zip
TensorBoard:
  tensorboard --logdir tb_focus
"""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import argparse, numpy as np
from collections import deque
from pathlib import Path
from mpi3d_focus_env import MPI3DBookEnv, SPAWN_MIN, SPAWN_MAX
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback


class CurriculumTB(BaseCallback):
    def __init__(self, env_ref, curriculum=True, spawn_min=SPAWN_MIN,
                 spawn_max=SPAWN_MAX, print_every=5000):
        super().__init__(0)
        self.env_ref=env_ref; self.curriculum=curriculum
        self.print_every=print_every; self._next=print_every
        self.succ=deque(maxlen=50); self.dist=deque(maxlen=50); self.prec=deque(maxlen=50)
        self.spawn_max=float(spawn_max)
        self._cur=min(self.spawn_max,max(float(spawn_min),0.025)); self._since=0
        if curriculum and env_ref is not None:
            env_ref.set_spawn_max(self._cur)
    def _on_step(self):
        for i,info in enumerate(self.locals.get("infos",[])):
            if self.locals.get("dones",[False]*99)[i]:
                self.succ.append(1 if info.get("success") else 0)
                self.dist.append(info.get("dist",np.nan))
                self.prec.append(1 if info.get("precision") else 0)
                self._since+=1
        if self.succ:
            self.logger.record("custom/success_rate_50",float(np.mean(self.succ)))
            self.logger.record("custom/dist_to_target",float(np.nanmean(self.dist)))
            self.logger.record("custom/precision_1cm_50",float(np.mean(self.prec)))
            self.logger.record("custom/spawn_max",self._cur)
        # success-gated spawn growth
        if self.curriculum and self.env_ref is not None and self._since>=40:
            if len(self.succ)>=40 and np.mean(self.succ)>=0.55 and self._cur<self.spawn_max:
                self._cur=min(self.spawn_max,self._cur+0.01); self._since=0
                self.env_ref.set_spawn_max(self._cur)
                print(f"[curriculum] spawn_max -> {self._cur:.3f} m",flush=True)
        if self.num_timesteps>=self._next:
            self._next+=self.print_every
            sr=100*np.mean(self.succ) if self.succ else 0
            md=np.nanmean(self.dist) if self.dist else float('nan')
            print(f"[{self.num_timesteps:>7}] success50={sr:5.1f}%  dist={md:.4f}m  spawn_max={self._cur:.3f}",flush=True)
        return True


def evaluate(model, episodes=100, seed=1000, success_thresh=0.02,
             target=(0.02,0.02,0.10), spawn_min=0.01, spawn_max=0.06,
             max_steps=400):
    env=MPI3DBookEnv(success_thresh=success_thresh, seed=seed,
                     target=target, max_steps=max_steps)
    env.set_spawn_range(spawn_min,spawn_max)
    succ=prec=oob=0; dists=[]
    for _ in range(episodes):
        obs,_=env.reset(); done=False; info={"success":False,"oob":False,"dist":9,"precision":False}
        while not done:
            a,_=model.predict(obs,deterministic=True)
            obs,r,term,trunc,info=env.step(a); done=term or trunc
        succ+=int(info["success"]); prec+=int(info["precision"]); oob+=int(info["oob"]); dists.append(info["dist"])
    env.close()
    return succ/episodes, prec/episodes, oob, float(np.mean(dists))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--algo",choices=["ppo","sac"],default="sac")
    ap.add_argument("--steps",type=int,default=200000)
    ap.add_argument("--curriculum",action="store_true")
    ap.add_argument("--model",default=None)
    ap.add_argument("--eval-only",action="store_true")
    ap.add_argument("--episodes",type=int,default=100)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--target-cm",type=float,nargs=3,metavar=("X","Y","Z"),
                    default=(2.0,2.0,10.0))
    ap.add_argument("--spawn-min-cm",type=float,default=1.0)
    ap.add_argument("--spawn-max-cm",type=float,default=6.0)
    ap.add_argument("--maxsteps",type=int,default=400)
    ap.add_argument("--logdir",default="tb_focus")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--video-out",default="easy_3d_focus_coil_sac.mp4")
    ap.add_argument("--video-episodes",type=int,default=10)
    ap.add_argument("--no-video",action="store_true")
    ap.add_argument("--checkpoint-freq",type=int,default=25000)
    args=ap.parse_args()

    from stable_baselines3 import PPO, SAC
    name=args.model or f"mpi3d_focus_{args.algo}"
    thr=args.success_cm/100.0
    target=np.asarray(args.target_cm,dtype=float)/100.0
    spawn_min=args.spawn_min_cm/100.0
    spawn_max=args.spawn_max_cm/100.0
    if not 0 < spawn_min <= spawn_max:
        ap.error("require 0 < --spawn-min-cm <= --spawn-max-cm")

    def run_eval_and_video(model):
        sr,pr,oob,md=evaluate(
            model,args.episodes,seed=args.seed+1000,success_thresh=thr,
            target=target,spawn_min=spawn_min,spawn_max=spawn_max,
            max_steps=args.maxsteps)
        print(f"[eval] success@{args.success_cm:g}cm {sr*100:.1f}%  "
              f"precision@1cm {pr*100:.1f}%  oob {oob}  "
              f"mean_final_dist {md:.4f} m",flush=True)
        if not args.no_video:
            from render_focus_sac import render_model
            render_model(model=model,episodes=args.video_episodes,
                         max_steps=args.maxsteps,success_thresh=thr,
                         target=target,spawn_min=spawn_min,spawn_max=spawn_max,
                         out=args.video_out,seed=args.seed+2000)

    if args.eval_only:
        model=(PPO if args.algo=="ppo" else SAC).load(name)
        run_eval_and_video(model)
        return

    env=MPI3DBookEnv(success_thresh=thr,seed=args.seed,target=target,
                     max_steps=args.maxsteps)
    env.set_spawn_range(spawn_min,spawn_max)
    if args.algo=="sac":
        model=SAC("MlpPolicy",env,verbose=1,buffer_size=300000,batch_size=256,gamma=0.99,
                  tau=0.005,learning_rate=3e-4,learning_starts=3000,
                  ent_coef="auto_0.5",target_entropy=-3.0,   # 3-D continuous action
                  policy_kwargs=dict(net_arch=[256,256]),tensorboard_log=args.logdir,seed=args.seed)
    else:
        model=PPO("MlpPolicy",env,verbose=1,n_steps=2048,batch_size=256,gamma=0.99,
                  gae_lambda=0.95,ent_coef=0.0,learning_rate=3e-4,
                  policy_kwargs=dict(net_arch=[128,128]),tensorboard_log=args.logdir,seed=args.seed)

    cb=CurriculumTB(env,curriculum=args.curriculum,
                    spawn_min=spawn_min,spawn_max=spawn_max)
    callbacks=[cb]
    if args.checkpoint_freq>0:
        checkpoint_dir=Path("checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)
        callbacks.append(CheckpointCallback(
            save_freq=args.checkpoint_freq,save_path=str(checkpoint_dir),
            name_prefix=Path(name).stem))
    model.learn(total_timesteps=args.steps,tb_log_name=f"{args.algo}_focus",
                callback=callbacks)
    model.save(name); print(f"saved {name}.zip",flush=True)
    env.close()
    run_eval_and_video(model)


if __name__=="__main__":
    main()
