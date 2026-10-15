"""Experiment 8: every reward design, in the same environment as Experiments 1-3.

Reward designs (waypoint, shell, well, rings by default; sparse, dense, pbrs are also
available so everything can be re-run in one place) are trained with SAC and PPO under
exactly the Experiment 1/3 protocol: target (-2,-5,10) cm, spawn 3-10 cm, success 2 cm,
400-step episodes, 200,000 training steps, identical SAC/PPO settings, evaluation of 100
deterministic episodes (evaluation seed 10000) every 25,000 steps, 5 seeds.
Because the evaluation seeds match, every reward is tested from the SAME 100 start points.

Comparable metric for ALL rewards: eval_threshold_rate (closest distance <= 2 cm).
For the 'rings' reward the episode continues past 2 cm (it ends on a 15-step hold inside
1 cm), so eval_precision_rate / info['precision'] reports the 1 cm hold separately.

Recommended PowerShell command (40 runs):

    py train_experiment8.py --algorithms sac ppo --rewards waypoint shell well rings --seeds 0 1 2 3 4 --steps 200000 --eval-episodes 100

Quick smoke test:

    py train_experiment8.py --algorithms sac ppo --rewards waypoint --seeds 0 --steps 10000 --eval-episodes 20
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
from typing import Iterable

import numpy as np

from experiment8_env import Experiment8Env

# --- SAFETY CHECK: refuse to run if starts can fall outside the workspace -----
import inspect as _inspect
if "spawn_rejections" not in _inspect.getsource(Experiment8Env.reset):
    raise RuntimeError("experiment8_env.py is missing the spawn-rejection check; do not train with it.")
del _inspect
# ------------------------------------------------------------------------------


REWARD_TYPES = ("waypoint", "shell", "well", "rings", "sparse", "dense", "pbrs")
DEFAULT_REWARDS = ("waypoint", "shell", "well", "rings")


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


def make_env(args: argparse.Namespace, reward_type: str, seed: int) -> Experiment8Env:
    target = np.asarray(args.target_cm, dtype=float) / 100.0
    env = Experiment8Env(
        xml=args.xml,
        reward_type=reward_type,
        success_thresh=args.success_cm / 100.0,
        target=target,
        max_steps=args.max_steps,
        seed=seed,
    )
    env.set_spawn_range(args.spawn_min_cm / 100.0, args.spawn_max_cm / 100.0)
    return env


def evaluate_model(model, args: argparse.Namespace, reward_type: str, seed: int):
    """Evaluate every reward using identical deterministic start seeds."""
    env = make_env(args, reward_type, seed)
    rows = []
    success_threshold = args.success_cm / 100.0
    precision_threshold = args.precision_cm / 100.0

    for episode in range(args.eval_episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        steps = 0
        closest = math.inf
        success = False
        out_of_bounds = False
        final_distance = math.nan

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            steps += 1
            final_distance = float(info["dist"])
            closest = min(closest, final_distance)
            success = bool(info.get("success", False))
            out_of_bounds = bool(info.get("oob", False))

        rows.append(
            {
                "episode": episode + 1,
                "reward_type": reward_type,
                "evaluation_seed": seed,
                "success": int(success),
                "out_of_bounds": int(out_of_bounds),
                "closest_distance_m": float(closest),
                "closest_distance_mm": float(closest * 1000.0),
                "final_distance_m": float(final_distance),
                "final_distance_mm": float(final_distance * 1000.0),
                "steps": steps,
                "reached_threshold": int(closest <= success_threshold),
                "precision_threshold": int(closest <= precision_threshold),
            }
        )

    env.close()
    distances = np.asarray([r["closest_distance_m"] for r in rows], dtype=float)
    successes = np.asarray([r["success"] for r in rows], dtype=float)
    reached = np.asarray([r["reached_threshold"] for r in rows], dtype=float)
    precision = np.asarray([r["precision_threshold"] for r in rows], dtype=float)
    oobs = np.asarray([r["out_of_bounds"] for r in rows], dtype=float)
    success_steps = [r["steps"] for r in rows if r["success"]]

    metrics = {
        "eval_episodes": len(rows),
        "eval_success_rate": float(np.mean(successes)),
        "eval_threshold_rate": float(np.mean(reached)),
        "eval_precision_rate": float(np.mean(precision)),
        "eval_oob_rate": float(np.mean(oobs)),
        "eval_mean_closest_distance_m": float(np.mean(distances)),
        "eval_median_closest_distance_m": float(np.median(distances)),
        "eval_std_closest_distance_m": float(np.std(distances, ddof=1))
        if len(distances) > 1
        else 0.0,
        "eval_mean_success_steps": float(np.mean(success_steps))
        if success_steps
        else math.nan,
    }
    return metrics, rows


class EvaluationCallbackFactory:
    @staticmethod
    def make(args, reward_type: str, eval_seed: int):
        from stable_baselines3.common.callbacks import BaseCallback

        class EvaluationCallback(BaseCallback):
            def __init__(self):
                super().__init__(verbose=0)
                self.next_eval = int(args.eval_freq)
                self.eval_seed = int(eval_seed)
                self.train_successes = []
                self.curve_rows = []

            def _on_step(self):
                infos = self.locals.get("infos", [])
                dones = self.locals.get("dones", [])
                for i, info in enumerate(infos):
                    if i < len(dones) and bool(dones[i]):
                        self.train_successes.append(int(bool(info.get("success", False))))

                if self.num_timesteps >= self.next_eval:
                    metrics, _ = evaluate_model(self.model, args, reward_type, self.eval_seed)
                    self.curve_rows.append(
                        {
                            "step": self.num_timesteps,
                            "reward_type": reward_type,
                            "eval_success_rate": metrics["eval_success_rate"],
                            "eval_threshold_rate": metrics["eval_threshold_rate"],
                            "eval_precision_rate": metrics["eval_precision_rate"],
                            "eval_mean_closest_distance_mm": metrics["eval_mean_closest_distance_m"] * 1000.0,
                            "eval_median_closest_distance_mm": metrics["eval_median_closest_distance_m"] * 1000.0,
                            "eval_oob_rate": metrics["eval_oob_rate"],
                        }
                    )
                    self.logger.record("experiment8/eval_success_rate", metrics["eval_success_rate"])
                    self.logger.record("experiment8/eval_threshold_rate", metrics["eval_threshold_rate"])
                    self.logger.record("experiment8/eval_precision_rate", metrics["eval_precision_rate"])
                    self.logger.record("experiment8/eval_mean_closest_mm", metrics["eval_mean_closest_distance_m"] * 1000.0)
                    self.logger.record("experiment8/eval_median_closest_mm", metrics["eval_median_closest_distance_m"] * 1000.0)
                    self.logger.record("experiment8/eval_oob_rate", metrics["eval_oob_rate"])
                    if self.train_successes:
                        self.logger.record("experiment8/train_success_rate_50", float(np.mean(self.train_successes[-50:])))
                    self.logger.dump(self.num_timesteps)
                    print(
                        f"[{self.num_timesteps:>7}] {reward_type:6s} "
                        f"eval_success={100.0 * metrics['eval_success_rate']:5.1f}% "
                        f"closest={1000.0 * metrics['eval_mean_closest_distance_m']:6.1f} mm",
                        flush=True,
                    )
                    self.next_eval += int(args.eval_freq)
                return True

        return EvaluationCallback()


def create_model(args, env, seed: int, tensorboard_dir: Path, run_id: str, algorithm: str):
    from stable_baselines3 import PPO, SAC

    if algorithm == "sac":
        return SAC(
            "MlpPolicy",
            env,
            verbose=1,
            seed=seed,
            device=args.device,
            tensorboard_log=str(tensorboard_dir),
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
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
        device=args.device,
        tensorboard_log=str(tensorboard_dir),
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,
        learning_rate=3e-4,
        policy_kwargs=dict(net_arch=[128, 128]),
    )


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalised_success_auc(curve_rows: list[dict], total_steps: int) -> float:
    """Compute the success-learning AUC without deprecated NumPy helpers."""
    if len(curve_rows) < 2 or total_steps <= 0:
        return math.nan
    x = np.asarray([float(row["step"]) for row in curve_rows], dtype=float)
    y = np.asarray([float(row["eval_success_rate"]) for row in curve_rows], dtype=float)
    # Trapezoidal integration written explicitly for NumPy 2.4+, where the
    # former np.trapz alias is no longer available.
    area = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    return area / float(total_steps)


def train_one(args, algorithm: str, reward_type: str, seed: int, summary_rows: list[dict]) -> None:
    set_global_seed(seed)
    run_id = f"{algorithm}_{reward_type}_seed{seed}"
    model_path = Path(args.models_dir) / run_id
    tensorboard_dir = Path(args.tensorboard_dir)
    checkpoint_dir = Path(args.checkpoints_dir) / run_id
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(args, reward_type, seed)
    obs, _ = env.reset(seed=seed)
    if obs.shape != env.observation_space.shape:
        raise RuntimeError(f"observation shape mismatch: {obs.shape} vs {env.observation_space.shape}")
    env.step(env.action_space.sample())
    env.reset(seed=seed)

    model = create_model(args, env, seed, tensorboard_dir, run_id, algorithm)
    callback = EvaluationCallbackFactory.make(args, reward_type, args.eval_seed)
    from stable_baselines3.common.callbacks import CheckpointCallback

    checkpoint = CheckpointCallback(
        save_freq=max(1, int(args.checkpoint_freq)),
        save_path=str(checkpoint_dir),
        name_prefix=run_id,
    )
    print(f"\n=== START {run_id}: {args.steps:,} steps ===", flush=True)
    model.learn(
        total_timesteps=args.steps,
        tb_log_name=run_id,
        callback=[callback, checkpoint],
    )
    model.save(str(model_path))
    env.close()

    curve_path = Path(args.results_dir) / f"{run_id}_learning_curve.csv"
    write_csv(curve_path, callback.curve_rows)
    metrics, episode_rows = evaluate_model(model, args, reward_type, args.eval_seed)
    write_csv(Path(args.results_dir) / f"{run_id}_episodes.csv", episode_rows)
    summary = {
        "run_id": run_id,
        "algorithm": algorithm,
        "reward_type": reward_type,
        "training_seed": seed,
        "training_steps": args.steps,
        "target_x_cm": args.target_cm[0],
        "target_y_cm": args.target_cm[1],
        "target_z_cm": args.target_cm[2],
        "spawn_min_cm": args.spawn_min_cm,
        "spawn_max_cm": args.spawn_max_cm,
        "success_threshold_cm": args.success_cm,
        "eval_seed": args.eval_seed,
        "model_path": str(model_path.with_suffix(".zip")),
        "tensorboard_run": run_id,
        "steps_to_80pct_success": next(
            (row["step"] for row in callback.curve_rows if row["eval_success_rate"] >= 0.80),
            math.nan,
        ),
        "success_curve_auc": normalised_success_auc(callback.curve_rows, args.steps),
        **metrics,
    }
    summary_rows.append(summary)
    write_csv(Path(args.results_dir) / "experiment8_summary.csv", summary_rows)
    print(
        f"=== END {run_id}: success={100.0 * metrics['eval_success_rate']:.1f}% "
        f"precision@{args.precision_cm:g}cm={100.0 * metrics['eval_precision_rate']:.1f}% "
        f"mean_closest={1000.0 * metrics['eval_mean_closest_distance_m']:.1f} mm "
        f"median={1000.0 * metrics['eval_median_closest_distance_m']:.1f} mm ===",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--algorithms", nargs="+", choices=["sac", "ppo"], default=["sac", "ppo"])
    parser.add_argument("--rewards", nargs="+", choices=list(REWARD_TYPES), default=list(DEFAULT_REWARDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-freq", type=int, default=25000)
    parser.add_argument("--checkpoint-freq", type=int, default=25000)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--precision-cm", type=float, default=0.5)
    parser.add_argument("--target-cm", nargs=3, type=float, default=[-2.0, -5.0, 10.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--spawn-min-cm", type=float, default=3.0)
    parser.add_argument("--spawn-max-cm", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--xml", default=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="device of the neural networks (auto = cuda if available)")
    parser.add_argument("--models-dir", default="experiment8_models")
    parser.add_argument("--tensorboard-dir", default="experiment8_tb")
    parser.add_argument("--checkpoints-dir", default="experiment8_checkpoints")
    parser.add_argument("--results-dir", default="experiment8_results")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed runs listed in experiment8_summary.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.eval_episodes <= 0:
        raise SystemExit("--steps and --eval-episodes must be positive")
    if not (0.0 < args.spawn_min_cm <= args.spawn_max_cm):
        raise SystemExit("require 0 < --spawn-min-cm <= --spawn-max-cm")
    if not (0.0 < args.precision_cm <= args.success_cm):
        raise SystemExit("require 0 < --precision-cm <= --success-cm")

    try:
        import torch
        print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}, requested device: {args.device}", flush=True)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but no CUDA GPU is available")
    except ImportError:
        raise SystemExit("PyTorch is not installed")

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    with (Path(args.results_dir) / "experiment8_config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    summary_path = Path(args.results_dir) / "experiment8_summary.csv"
    summary_rows: list[dict] = read_csv_rows(summary_path) if args.resume else []
    completed = {row.get("run_id") for row in summary_rows}
    for algorithm in args.algorithms:
        for reward_type in args.rewards:
            for seed in args.seeds:
                run_id = f"{algorithm}_{reward_type}_seed{seed}"
                if args.resume and run_id in completed:
                    print(f"Skipping completed {run_id}", flush=True)
                    continue
                train_one(args, algorithm, reward_type, seed, summary_rows)
                completed.add(run_id)
    print("\nAll runs complete. Results are in experiment8_results and experiment8_tb.", flush=True)


if __name__ == "__main__":
    main()
