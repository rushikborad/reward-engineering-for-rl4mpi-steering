"""
Train an RL agent on the focus-field 3D MPI environment (mpi3d_book_env_fixed).

The focus coils extend the reachable range far beyond drive-only (~5 cm -> ~15 cm),
so targets can be placed much farther out. A success-gated curriculum grows the
spawn distance as the agent succeeds.

Train:
  py mpi3d_book_train.py --algo sac --steps 200000 --curriculum --success-cm 3
Evaluate:
  py mpi3d_book_train.py --eval-only --algo sac --model mpi3d_book_sac --episodes 100
TensorBoard:
  tensorboard --logdir tb_book
"""
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse, numpy as np
from collections import deque
from mpi3d_book_env_fixed import MPI3DBookEnv, make_env, SPAWN_MIN, SPAWN_MAX
from stable_baselines3.common.callbacks import BaseCallback


class CurriculumTB(BaseCallback):
    def __init__(self, env_ref, curriculum=True, print_every=5000):
        super().__init__(0)
        self.env_ref=env_ref; self.curriculum=curriculum
        self.print_every=print_every; self._next=print_every
        self.succ=deque(maxlen=50); self.dist=deque(maxlen=50); self.prec=deque(maxlen=50)
        self._cur=max(SPAWN_MIN,0.025); self._since=0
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
            if len(self.succ)>=1 and np.mean(self.succ)>=0.55 and self._cur<SPAWN_MAX:
                self._cur=min(SPAWN_MAX,self._cur+0.01); self._since=0
                self.env_ref.set_spawn_max(self._cur)
                print(f"[curriculum] spawn_max -> {self._cur:.3f} m",flush=True)
        if self.num_timesteps>=self._next:
            self._next+=self.print_every
            sr=100*np.mean(self.succ) if self.succ else 0
            md=np.nanmean(self.dist) if self.dist else float('nan')
            print(f"[{self.num_timesteps:>7}] success50={sr:5.1f}%  dist={md:.4f}m  spawn_max={self._cur:.3f}",flush=True)
        return True


def evaluate(model, episodes=100, seed=1000, success_thresh=0.03):
    env=MPI3DBookEnv(success_thresh=success_thresh, seed=seed)
    succ=prec=oob=0; dists=[]
    for _ in range(episodes):
        obs,_=env.reset(); done=False; info={"success":False,"oob":False,"dist":9,"precision":False}
        while not done:
            a,_=model.predict(obs,deterministic=True)
            obs,r,term,trunc,info=env.step(a); done=term or trunc
        succ+=int(info["success"]); prec+=int(info["precision"]); oob+=int(info["oob"]); dists.append(info["dist"])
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
    ap.add_argument("--logdir",default="tb_book")
    ap.add_argument("--seed",type=int,default=0)
    args=ap.parse_args()

    from stable_baselines3 import PPO, SAC
    name=args.model or f"mpi3d_book_{args.algo}"
    thr=args.success_cm/100.0

    if args.eval_only:
        model=(PPO if args.algo=="ppo" else SAC).load(name)
        sr,pr,oob,md=evaluate(model,args.episodes,success_thresh=thr)
        print(f"[eval] success@{args.success_cm}cm {sr*100:.1f}%  precision@1cm {pr*100:.1f}%  oob {oob}  mean_dist {md:.4f} m")
        return

    env=MPI3DBookEnv(success_thresh=thr, seed=args.seed)
    if args.algo=="sac":
        model=SAC("MlpPolicy",env,verbose=1,buffer_size=300000,batch_size=256,gamma=0.99,
                  tau=0.005,learning_rate=3e-4,learning_starts=3000,
                  ent_coef="auto_0.5",target_entropy=-3.0,   # keep exploring (6-D action)
                  policy_kwargs=dict(net_arch=[256,256]),tensorboard_log=args.logdir,seed=args.seed)
    else:
        model=PPO("MlpPolicy",env,verbose=1,n_steps=2048,batch_size=256,gamma=0.99,
                  gae_lambda=0.95,ent_coef=0.0,learning_rate=3e-4,
                  policy_kwargs=dict(net_arch=[128,128]),tensorboard_log=args.logdir,seed=args.seed)

    cb=CurriculumTB(env, curriculum=args.curriculum)
    model.learn(total_timesteps=args.steps,tb_log_name=f"{args.algo}_focus",callback=cb)
    model.save(name); print(f"saved {name}.zip",flush=True)
    sr,pr,oob,md=evaluate(model,args.episodes,success_thresh=thr)
    print(f"[eval] success@{args.success_cm}cm {sr*100:.1f}%  precision@1cm {pr*100:.1f}%  mean_dist {md:.4f} m",flush=True)


if __name__=="__main__":
    main()