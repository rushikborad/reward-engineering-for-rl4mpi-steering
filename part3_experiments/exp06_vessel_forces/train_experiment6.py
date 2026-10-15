"""Experiment 6: effect of blood-flow, gravity and roughness forces.

The script trains baseline SAC and force-aware SAC models, then evaluates each
model under clean, gravity-only, blood-flow/pressure-only, roughness-only and
combined force profiles.  Force magnitudes are deliberately command-line
parameters, because the current XML has no calibrated vessel or particle
material data.
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np

from force_env import ForceMPI3DEnv


def profiles(args):
    zero = dict(blood_velocity_m_s=(0, 0, 0), pressure_gradient_pa_m=(0, 0, 0), effective_gravity_m_s2=0.0, roughness_mu=0.0, roughness_normal_force_n=args.roughness_normal_force_n)
    gravity = {**zero, "effective_gravity_m_s2": args.gravity_m_s2}
    blood = {**zero, "blood_velocity_m_s": (args.blood_velocity_m_s, 0, 0), "pressure_gradient_pa_m": (args.pressure_gradient_pa_m, 0, 0)}
    rough = {**zero, "roughness_mu": args.roughness_mu}
    combined = dict(blood_velocity_m_s=(args.blood_velocity_m_s, 0, 0), pressure_gradient_pa_m=(args.pressure_gradient_pa_m, 0, 0), effective_gravity_m_s2=args.gravity_m_s2, roughness_mu=args.roughness_mu, roughness_normal_force_n=args.roughness_normal_force_n)
    return {"clean": zero, "gravity": gravity, "blood": blood, "roughness": rough, "combined": combined}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def make_env(args, profile, seed):
    env = ForceMPI3DEnv(xml=args.xml, target=np.asarray(args.target_cm) / 100.0, max_steps=args.max_steps, success_thresh=args.success_cm / 100.0, seed=seed, **profile)
    env.set_spawn_range(args.spawn_min_cm / 100.0, args.spawn_max_cm / 100.0)
    return env


def csv_write(path, rows):
    rows = list(rows)
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def evaluate(model, args, profile_name, profile, seed):
    env = make_env(args, profile, seed); rows=[]
    for ep in range(args.eval_episodes):
        obs,_=env.reset(seed=seed+ep); done=False; closest=math.inf; success=False; oob=False; steps=0; force_sum={k:0.0 for k in ['force_magnetic_n','force_stokes_n','force_blood_n','force_pressure_n','force_gravity_n','force_roughness_n','force_total_n']}
        while not done:
            action,_=model.predict(obs, deterministic=True)
            obs,_,term,trunc,info=env.step(action); done=bool(term or trunc); steps+=1
            closest=min(closest,float(info['dist'])); success=bool(info['success']); oob=bool(info['oob'])
            for k in force_sum: force_sum[k]+=float(info[k])
        row={'episode':ep+1,'profile':profile_name,'success':int(success),'out_of_bounds':int(oob),'closest_distance_mm':closest*1000.0,'precision_0p5cm':int(closest<=args.precision_cm/100.0),'steps':steps}
        for k,v in force_sum.items(): row['mean_'+k]=v/max(steps,1)
        rows.append(row)
    env.close(); return rows


def build_model(args, env, seed, tb, run_id):
    from stable_baselines3 import SAC
    return SAC('MlpPolicy',env,verbose=1,seed=seed,tensorboard_log=str(tb),buffer_size=300000,batch_size=256,gamma=.99,tau=.005,learning_rate=3e-4,learning_starts=3000,ent_coef='auto_0.5',target_entropy=-3.0,policy_kwargs=dict(net_arch=[256,256]))


def train(args, mode, seed, summary):
    seed_all(seed); profs=profiles(args); train_profile=profs['clean'] if mode=='baseline' else profs['combined']; run_id=f'sac_{mode}_seed{seed}'
    env=make_env(args,train_profile,seed); from stable_baselines3.common.callbacks import CheckpointCallback
    model=build_model(args,env,seed,Path(args.tensorboard_dir),run_id); ck=Path(args.checkpoints_dir)/run_id; ck.mkdir(parents=True,exist_ok=True)
    model.learn(total_timesteps=args.steps,tb_log_name=run_id,callback=CheckpointCallback(save_freq=max(1,args.checkpoint_freq),save_path=str(ck),name_prefix=run_id)); model_dir=Path(args.models_dir); model_dir.mkdir(parents=True,exist_ok=True); model.save(str(model_dir/run_id)); env.close()
    for pname,prof in profs.items():
        rows=evaluate(model,args,pname,prof,args.eval_seed); csv_write(Path(args.results_dir)/f'{run_id}_{pname}_episodes.csv',rows)
        d=np.asarray([r['closest_distance_mm'] for r in rows]); summary.append({'run_id':run_id,'mode':mode,'seed':seed,'profile':pname,'training_steps':args.steps,'target_cm':str(args.target_cm),'success_rate':np.mean([r['success'] for r in rows]),'precision_rate':np.mean([r['precision_0p5cm'] for r in rows]),'oob_rate':np.mean([r['out_of_bounds'] for r in rows]),'mean_closest_mm':np.mean(d),'median_closest_mm':np.median(d),'mean_force_blood_n':np.mean([r['mean_force_blood_n'] for r in rows]),'mean_force_gravity_n':np.mean([r['mean_force_gravity_n'] for r in rows]),'mean_force_roughness_n':np.mean([r['mean_force_roughness_n'] for r in rows])})
    csv_write(Path(args.results_dir)/'experiment6_summary.csv',summary)
    print(f'completed {run_id}',flush=True)


def main():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--modes',nargs='+',choices=['baseline','force_aware'],default=['baseline','force_aware']); p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]); p.add_argument('--steps',type=int,default=200000); p.add_argument('--eval-episodes',type=int,default=100); p.add_argument('--eval-seed',type=int,default=10000); p.add_argument('--checkpoint-freq',type=int,default=25000); p.add_argument('--target-cm',nargs=3,type=float,default=[-2,-3,10]); p.add_argument('--spawn-min-cm',type=float,default=3); p.add_argument('--spawn-max-cm',type=float,default=10); p.add_argument('--success-cm',type=float,default=2); p.add_argument('--precision-cm',type=float,default=.5); p.add_argument('--max-steps',type=int,default=400); p.add_argument('--blood-velocity-m-s',type=float,default=.01); p.add_argument('--pressure-gradient-pa-m',type=float,default=100.0); p.add_argument('--gravity-m-s2',type=float,default=.3); p.add_argument('--roughness-mu',type=float,default=.5); p.add_argument('--roughness-normal-force-n',type=float,default=.01); p.add_argument('--xml',default=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml"))); p.add_argument('--models-dir',default='experiment6_models'); p.add_argument('--tensorboard-dir',default='experiment6_tb'); p.add_argument('--checkpoints-dir',default='experiment6_checkpoints'); p.add_argument('--results-dir',default='experiment6_results'); args=p.parse_args()
    Path(args.results_dir).mkdir(parents=True,exist_ok=True); Path(args.tensorboard_dir).mkdir(parents=True,exist_ok=True); json.dump(vars(args),open(Path(args.results_dir)/'experiment6_config.json','w'),indent=2)
    summary=[]
    for mode in args.modes:
        for seed in args.seeds: train(args,mode,seed,summary)
    print('Experiment 6 complete. Results are in experiment6_results and experiment6_tb.',flush=True)


if __name__=='__main__': main()
