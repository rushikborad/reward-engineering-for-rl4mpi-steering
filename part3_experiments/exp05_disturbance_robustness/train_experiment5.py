"""Experiment 5: robustness of SAC under sensor and actuator disturbances.

Two training conditions are supported:

* nominal: clean observations and commands;
* robust: randomized sensor noise, actuator noise, episode bias and delay.

Both policies are evaluated with the same 100 seeded starts under four
conditions (clean, mild, medium and strong).  This gives a direct robustness
curve rather than claiming robustness from one clean evaluation.

Windows quick test:
    py train_experiment5.py --modes robust --steps 10000 --seeds 0 --eval-episodes 10

Full study:
    py train_experiment5.py --modes nominal robust --steps 200000 --seeds 0 1 2 3 4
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

from experiment5_env import Experiment5Env


PROFILES = {
    "clean": dict(obs_noise_cm=0.0, action_noise_std=0.0, action_delay_steps=0, action_bias_std=0.0),
    "mild": dict(obs_noise_cm=0.10, action_noise_std=0.05, action_delay_steps=0, action_bias_std=0.02),
    "medium": dict(obs_noise_cm=0.20, action_noise_std=0.10, action_delay_steps=1, action_bias_std=0.05),
    "strong": dict(obs_noise_cm=0.40, action_noise_std=0.15, action_delay_steps=2, action_bias_std=0.08),
}

# The robust policy is trained on the medium condition.  This is deliberately
# explicit so the thesis can state the training/evaluation distribution.
TRAIN_PROFILES = {
    "nominal": PROFILES["clean"],
    "robust": PROFILES["medium"],
}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_env(args, profile: dict, seed: int) -> Experiment5Env:
    target = np.asarray(args.target_cm, dtype=float) / 100.0
    env = Experiment5Env(
        xml=args.xml,
        target=target,
        max_steps=args.max_steps,
        success_thresh=args.success_cm / 100.0,
        seed=seed,
        **profile,
    )
    env.set_spawn_range(args.spawn_min_cm / 100.0, args.spawn_max_cm / 100.0)
    return env


def evaluate(model, args, profile_name: str, eval_seed: int):
    env = make_env(args, PROFILES[profile_name], eval_seed)
    rows = []
    success_cut = args.success_cm / 100.0
    precision_cut = args.precision_cm / 100.0
    for episode in range(args.eval_episodes):
        obs, _ = env.reset(seed=eval_seed + episode)
        done = False
        steps = 0
        closest = math.inf
        success = False
        oob = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            steps += 1
            closest = min(closest, float(info["dist"]))
            success = bool(info.get("success", False))
            oob = bool(info.get("oob", False))
        rows.append(
            {
                "episode": episode + 1,
                "condition": profile_name,
                "evaluation_seed": eval_seed,
                "success": int(success),
                "out_of_bounds": int(oob),
                "closest_distance_mm": closest * 1000.0,
                "reached_threshold": int(closest <= success_cut),
                "precision_0p5cm": int(closest <= precision_cut),
                "steps": steps,
            }
        )
    env.close()
    distances = np.asarray([r["closest_distance_mm"] for r in rows], dtype=float)
    successes = np.asarray([r["success"] for r in rows], dtype=float)
    reached = np.asarray([r["reached_threshold"] for r in rows], dtype=float)
    precision = np.asarray([r["precision_0p5cm"] for r in rows], dtype=float)
    oob = np.asarray([r["out_of_bounds"] for r in rows], dtype=float)
    successful_steps = [r["steps"] for r in rows if r["success"]]
    metrics = {
        "eval_episodes": len(rows),
        "success_rate": float(np.mean(successes)),
        "threshold_rate": float(np.mean(reached)),
        "precision_rate": float(np.mean(precision)),
        "oob_rate": float(np.mean(oob)),
        "mean_closest_mm": float(np.mean(distances)),
        "median_closest_mm": float(np.median(distances)),
        "std_closest_mm": float(np.std(distances, ddof=1)) if len(distances) > 1 else 0.0,
        "mean_success_steps": float(np.mean(successful_steps)) if successful_steps else math.nan,
    }
    return metrics, rows


def make_model(args, env, seed: int, tb_dir: Path, run_id: str):
    from stable_baselines3 import SAC

    return SAC(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
        tensorboard_log=str(tb_dir),
        buffer_size=300000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        learning_rate=3e-4,
        learning_starts=3000,
        ent_coef="auto_0.5",
        target_entropy=-3.0,
        policy_kwargs=dict(net_arch=[256, 256]),
    )


def normalised_auc(curve: list[dict], total_steps: int) -> float:
    if len(curve) < 2:
        return math.nan
    x = np.asarray([float(r["step"]) for r in curve])
    y = np.asarray([float(r["success_rate"]) for r in curve])
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) / total_steps)


def train_one(args, mode: str, seed: int, summary_rows: list[dict]) -> None:
    set_global_seed(seed)
    run_id = f"sac_{mode}_seed{seed}"
    profile = TRAIN_PROFILES[mode]
    env = make_env(args, profile, seed)
    model_dir = Path(args.models_dir); model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoints_dir) / run_id; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = Path(args.tensorboard_dir); tb_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir); results_dir.mkdir(parents=True, exist_ok=True)

    # A lightweight callback evaluates all four disturbance levels during
    # training, producing a directly plot-able robustness learning curve.
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

    class CurveCallback(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.next_eval = int(args.eval_freq)
            self.rows = []

        def _on_step(self):
            if self.num_timesteps >= self.next_eval:
                for condition in PROFILES:
                    metrics, _ = evaluate(self.model, args, condition, args.eval_seed)
                    row = {"step": self.num_timesteps, "run_id": run_id, "mode": mode, "condition": condition, **metrics}
                    self.rows.append(row)
                    self.logger.record(f"experiment5/{condition}_success_rate", metrics["success_rate"])
                    self.logger.record(f"experiment5/{condition}_mean_closest_mm", metrics["mean_closest_mm"])
                self.logger.dump(self.num_timesteps)
                clean = [r for r in self.rows if r["condition"] == "clean"][-1]
                medium = [r for r in self.rows if r["condition"] == "medium"][-1]
                print(
                    f"[{self.num_timesteps:>7}] {run_id:20s} "
                    f"clean={100*clean['success_rate']:5.1f}% "
                    f"medium={100*medium['success_rate']:5.1f}% "
                    f"medium_closest={medium['mean_closest_mm']:5.1f} mm",
                    flush=True,
                )
                self.next_eval += int(args.eval_freq)
            return True

    curve = CurveCallback()
    checkpoint = CheckpointCallback(save_freq=max(1, args.checkpoint_freq), save_path=str(checkpoint_dir), name_prefix=run_id)
    model = make_model(args, env, seed, tb_dir, run_id)
    print(f"\n=== START {run_id}: {args.steps:,} steps; training profile={mode} ===", flush=True)
    model.learn(total_timesteps=args.steps, tb_log_name=run_id, callback=[curve, checkpoint])
    model_path = model_dir / run_id
    model.save(str(model_path))
    env.close()

    write_csv(results_dir / f"{run_id}_learning_curve.csv", curve.rows)
    for condition in PROFILES:
        metrics, rows = evaluate(model, args, condition, args.eval_seed)
        write_csv(results_dir / f"{run_id}_{condition}_episodes.csv", rows)
        summary_rows.append({
            "run_id": run_id,
            "mode": mode,
            "training_seed": seed,
            "training_steps": args.steps,
            "evaluation_condition": condition,
            "target_x_cm": args.target_cm[0], "target_y_cm": args.target_cm[1], "target_z_cm": args.target_cm[2],
            "spawn_min_cm": args.spawn_min_cm, "spawn_max_cm": args.spawn_max_cm,
            "success_threshold_cm": args.success_cm, "precision_cm": args.precision_cm,
            "model_path": str(model_path.with_suffix(".zip")),
            "steps_to_80pct_clean": next((r["step"] for r in curve.rows if r["condition"] == "clean" and r["success_rate"] >= 0.8), math.nan),
            "clean_success_auc": normalised_auc([r for r in curve.rows if r["condition"] == "clean"], args.steps),
            **metrics,
        })
        print(
            f"=== {run_id} / {condition}: success={100*metrics['success_rate']:.1f}% "
            f"precision@{args.precision_cm:g}cm={100*metrics['precision_rate']:.1f}% "
            f"mean_closest={metrics['mean_closest_mm']:.1f} mm ===",
            flush=True,
        )
    write_csv(results_dir / "experiment5_summary.csv", summary_rows)


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--modes", nargs="+", choices=["nominal", "robust"], default=["nominal", "robust"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-freq", type=int, default=25000)
    p.add_argument("--checkpoint-freq", type=int, default=25000)
    p.add_argument("--eval-seed", type=int, default=10000)
    p.add_argument("--success-cm", type=float, default=2.0)
    p.add_argument("--precision-cm", type=float, default=0.5)
    p.add_argument("--target-cm", nargs=3, type=float, default=[-2.0, -5.0, 10.0])
    p.add_argument("--spawn-min-cm", type=float, default=3.0)
    p.add_argument("--spawn-max-cm", type=float, default=10.0)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--xml", default=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")))
    p.add_argument("--models-dir", default="experiment5_models")
    p.add_argument("--tensorboard-dir", default="experiment5_tb")
    p.add_argument("--checkpoints-dir", default="experiment5_checkpoints")
    p.add_argument("--results-dir", default="experiment5_results")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.steps <= 0 or args.eval_episodes <= 0:
        raise SystemExit("--steps and --eval-episodes must be positive")
    if not (0 < args.spawn_min_cm <= args.spawn_max_cm):
        raise SystemExit("require 0 < spawn-min-cm <= spawn-max-cm")
    if not (0 < args.precision_cm <= args.success_cm):
        raise SystemExit("require 0 < precision-cm <= success-cm")
    results_dir = Path(args.results_dir); results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "experiment5_config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    summary_path = results_dir / "experiment5_summary.csv"
    summary_rows = read_csv(summary_path) if args.resume else []
    completed = {r.get("run_id") for r in summary_rows}
    for mode in args.modes:
        for seed in args.seeds:
            run_id = f"sac_{mode}_seed{seed}"
            if args.resume and run_id in completed:
                print(f"Skipping completed {run_id}", flush=True)
                continue
            train_one(args, mode, seed, summary_rows)
            completed.add(run_id)
    print("\nExperiment 5 complete. Results are in experiment5_results and experiment5_tb.", flush=True)


if __name__ == "__main__":
    main()

