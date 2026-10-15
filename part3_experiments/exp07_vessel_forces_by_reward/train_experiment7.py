"""Experiment 7: environmental-force effects under different rewards.

This experiment trains SAC separately for every reward/force combination:
  rewards: dense, sparse, pbrs
  forces: clean, gravity, blood, roughness, combined

The same force profile is used during training and evaluation for each run.
One seed is sufficient for the requested exploratory comparison, but the
result should be reported as a pilot study rather than a multi-seed estimate.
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


REWARDS = ("dense", "sparse", "pbrs")
FORCES = ("clean", "gravity", "blood", "roughness", "combined")


def profiles(args):
    zero = dict(
        blood_velocity_m_s=(0.0, 0.0, 0.0),
        pressure_gradient_pa_m=(0.0, 0.0, 0.0),
        effective_gravity_m_s2=0.0,
        roughness_mu=0.0,
        roughness_normal_force_n=args.roughness_normal_force_n,
    )
    gravity = {**zero, "effective_gravity_m_s2": args.gravity_m_s2}
    blood = {
        **zero,
        "blood_velocity_m_s": (args.blood_velocity_m_s, 0.0, 0.0),
        "pressure_gradient_pa_m": (args.pressure_gradient_pa_m, 0.0, 0.0),
    }
    roughness = {**zero, "roughness_mu": args.roughness_mu}
    combined = {
        "blood_velocity_m_s": (args.blood_velocity_m_s, 0.0, 0.0),
        "pressure_gradient_pa_m": (args.pressure_gradient_pa_m, 0.0, 0.0),
        "effective_gravity_m_s2": args.gravity_m_s2,
        "roughness_mu": args.roughness_mu,
        "roughness_normal_force_n": args.roughness_normal_force_n,
    }
    return {
        "clean": zero,
        "gravity": gravity,
        "blood": blood,
        "roughness": roughness,
        "combined": combined,
    }


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def make_env(args, profile, reward_type, seed):
    env = ForceMPI3DEnv(
        xml=args.xml,
        target=np.asarray(args.target_cm, dtype=float) / 100.0,
        max_steps=args.max_steps,
        success_thresh=args.success_cm / 100.0,
        seed=seed,
        reward_type=reward_type,
        **profile,
    )
    env.set_spawn_range(args.spawn_min_cm / 100.0, args.spawn_max_cm / 100.0)
    return env


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


FORCE_KEYS = (
    "force_magnetic_n",
    "force_stokes_n",
    "force_blood_n",
    "force_pressure_n",
    "force_gravity_n",
    "force_roughness_n",
    "force_total_n",
)


def evaluate(model, args, profile_name, profile, reward_type, seed, episodes=None):
    env = make_env(args, profile, reward_type, seed)
    rows = []
    n_episodes = episodes if episodes is not None else args.eval_episodes
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=args.eval_seed + seed * 1000 + episode)
        done = False
        closest = math.inf
        success = False
        oob = False
        steps = 0
        force_sum = {key: 0.0 for key in FORCE_KEYS}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            steps += 1
            closest = min(closest, float(info["dist"]))
            success = bool(info["success"])
            oob = bool(info["oob"])
            for key in FORCE_KEYS:
                force_sum[key] += float(info[key])
        row = {
            "episode": episode + 1,
            "reward": reward_type,
            "profile": profile_name,
            "success": int(success),
            "out_of_bounds": int(oob),
            "closest_distance_mm": closest * 1000.0,
            "precision_0p5cm": int(closest <= args.precision_cm / 100.0),
            "steps": steps,
        }
        for key, value in force_sum.items():
            row["mean_" + key] = value / max(steps, 1)
        rows.append(row)
    env.close()
    return rows


class EvalCurveCallback:
    """Small callback that logs success and distance to TensorBoard and CSV."""

    def __init__(self, profile, args, reward_type, profile_name, seed):
        from stable_baselines3.common.callbacks import BaseCallback

        class _Callback(BaseCallback):
            def __init__(self, outer):
                super().__init__(verbose=0)
                self.outer = outer
                self.curve = []
                self.next_eval = outer.args.eval_freq

            def _on_step(self):
                if self.num_timesteps < self.next_eval:
                    return True
                rows = evaluate(
                    self.model,
                    self.outer.args,
                    self.outer.profile_name,
                    self.outer.profile,
                    self.outer.reward_type,
                    self.outer.seed,
                    episodes=self.outer.args.curve_episodes,
                )
                success = float(np.mean([r["success"] for r in rows]))
                closest = float(np.mean([r["closest_distance_mm"] for r in rows]))
                oob = float(np.mean([r["out_of_bounds"] for r in rows]))
                self.logger.record("eval/success_rate", success)
                self.logger.record("eval/mean_closest_mm", closest)
                self.logger.record("eval/oob_rate", oob)
                self.logger.dump(self.num_timesteps)
                self.curve.append({
                    "steps": self.num_timesteps,
                    "success_rate": success,
                    "mean_closest_mm": closest,
                    "oob_rate": oob,
                })
                self.next_eval += self.outer.args.eval_freq
                return True

        self.profile = profile
        self.profile_name = profile_name
        self.reward_type = reward_type
        self.seed = seed
        self.args = args
        self.callback_class = _Callback

    def callback(self):
        return self.callback_class(self)


def build_model(args, env, seed):
    from stable_baselines3 import SAC

    return SAC(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
        tensorboard_log=str(args.tensorboard_dir),
        buffer_size=300000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        learning_rate=3e-4,
        learning_starts=3000,
        ent_coef="auto_0.5",
        target_entropy=-3.0,
        policy_kwargs={"net_arch": [256, 256]},
    )


def run_condition(args, reward_type, profile_name, profile, seed, summary):
    seed_all(seed)
    run_id = f"sac_{reward_type}_{profile_name}_seed{seed}"
    env = make_env(args, profile, reward_type, seed)
    model = build_model(args, env, seed)
    callback_helper = EvalCurveCallback(profile, args, reward_type, profile_name, seed)

    from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

    checkpoint_dir = Path(args.checkpoints_dir) / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq),
            save_path=str(checkpoint_dir),
            name_prefix=run_id,
        ),
        callback_helper.callback(),
    ])
    model.learn(total_timesteps=args.steps, tb_log_name=run_id, callback=callbacks)
    model_dir = Path(args.models_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_dir / run_id))
    env.close()

    curve_path = Path(args.results_dir) / f"{run_id}_learning_curve.csv"
    # The callback instance used by SB3 is stored in CallbackList; retrieve its curve.
    curve_rows = callbacks.callbacks[1].curve
    csv_write(curve_path, curve_rows)

    rows = evaluate(model, args, profile_name, profile, reward_type, seed)
    episode_path = Path(args.results_dir) / f"{run_id}_episodes.csv"
    csv_write(episode_path, rows)
    distances = np.asarray([row["closest_distance_mm"] for row in rows])
    summary.append({
        "run_id": run_id,
        "reward": reward_type,
        "force_profile": profile_name,
        "seed": seed,
        "training_steps": args.steps,
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "precision_rate": float(np.mean([row["precision_0p5cm"] for row in rows])),
        "oob_rate": float(np.mean([row["out_of_bounds"] for row in rows])),
        "mean_closest_mm": float(np.mean(distances)),
        "median_closest_mm": float(np.median(distances)),
        "mean_steps": float(np.mean([row["steps"] for row in rows])),
        "mean_force_blood_n": float(np.mean([row["mean_force_blood_n"] for row in rows])),
        "mean_force_pressure_n": float(np.mean([row["mean_force_pressure_n"] for row in rows])),
        "mean_force_gravity_n": float(np.mean([row["mean_force_gravity_n"] for row in rows])),
        "mean_force_roughness_n": float(np.mean([row["mean_force_roughness_n"] for row in rows])),
    })
    csv_write(Path(args.results_dir) / "experiment7_summary.csv", summary)
    print(f"completed {run_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--rewards", nargs="+", choices=REWARDS, default=list(REWARDS))
    parser.add_argument("--profiles", nargs="+", choices=FORCES, default=list(FORCES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--curve-episodes", type=int, default=20)
    parser.add_argument("--eval-freq", type=int, default=25000)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--checkpoint-freq", type=int, default=25000)
    parser.add_argument("--target-cm", nargs=3, type=float, default=[-2, -3, 10])
    parser.add_argument("--spawn-min-cm", type=float, default=3)
    parser.add_argument("--spawn-max-cm", type=float, default=10)
    parser.add_argument("--success-cm", type=float, default=2)
    parser.add_argument("--precision-cm", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--blood-velocity-m-s", type=float, default=0.01)
    parser.add_argument("--pressure-gradient-pa-m", type=float, default=100.0)
    parser.add_argument("--gravity-m-s2", type=float, default=0.3)
    parser.add_argument("--roughness-mu", type=float, default=0.5)
    parser.add_argument("--roughness-normal-force-n", type=float, default=0.01)
    parser.add_argument("--xml", default=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")))
    parser.add_argument("--models-dir", default="experiment7_models")
    parser.add_argument("--tensorboard-dir", default="experiment7_tb")
    parser.add_argument("--checkpoints-dir", default="experiment7_checkpoints")
    parser.add_argument("--results-dir", default="experiment7_results")
    args = parser.parse_args()

    if args.seeds != [0]:
        print("Warning: this experiment is configured as a one-seed pilot; received seeds:", args.seeds, flush=True)

    for directory in (args.results_dir, args.tensorboard_dir, args.models_dir, args.checkpoints_dir):
        Path(directory).mkdir(parents=True, exist_ok=True)
    with (Path(args.results_dir) / "experiment7_config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    all_profiles = profiles(args)
    summary = []
    for reward_type in args.rewards:
        for profile_name in args.profiles:
            for seed in args.seeds:
                run_condition(args, reward_type, profile_name, all_profiles[profile_name], seed, summary)
    print("Experiment 7 complete. Results are in experiment7_results and experiment7_tb.", flush=True)


if __name__ == "__main__":
    main()
