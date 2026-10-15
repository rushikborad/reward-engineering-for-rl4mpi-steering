"""Experiment 11 (RQ2): weight sweeps and a setting where smoothness binds.

Same cases, measures and PPO settings as Experiment 10. New options:
  --obs-noise-mm X : Gaussian sensor noise on the measured position, in training and in the test, so that jerky actions actually occur
  --suffix, --control-weight, --smooth-weight : run different penalty weights side by side
Example:
    py train_experiment11.py --cases smooth --smooth-weight 0.1 --suffix _w0.1 --obs-noise-mm 3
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

from experiment2_env import Experiment2Env


CASES = Experiment2Env.VALID_CASES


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


import gymnasium as gym


class NoisyPosition(gym.ObservationWrapper):
    """Adds Gaussian sensor noise to the measured position (and the target vector / distance derived from it)."""

    def __init__(self, env, sigma_m: float, seed: int = 0):
        super().__init__(env)
        self.sigma = float(sigma_m)
        self.rng = np.random.default_rng(seed)

    def observation(self, obs):
        if self.sigma <= 0:
            return obs
        o = np.array(obs, dtype=np.float32)
        pos = o[0:3] + self.rng.normal(0.0, self.sigma, 3)
        to_target = np.asarray(self.env.unwrapped._target, dtype=np.float64) - pos
        o[0:3] = pos
        o[9:12] = to_target
        o[12] = float(np.linalg.norm(to_target))
        return o


def make_env(args: argparse.Namespace, case: str, seed: int):
    target = np.asarray(args.target_cm, dtype=float) / 100.0
    env = Experiment2Env(
        xml=args.xml,
        constraint_case=case,
        success_thresh=args.success_cm / 100.0,
        target=target,
        max_steps=args.max_steps,
        seed=seed,
        control_weight=args.control_weight,
        smooth_weight=args.smooth_weight,
        fov_weight=args.fov_weight,
        fov_start=args.fov_start,
        fov_oob_penalty=args.fov_oob_penalty,
    )
    env.set_spawn_range(args.spawn_min_cm / 100.0, args.spawn_max_cm / 100.0)
    if args.obs_noise_mm > 0:
        env = NoisyPosition(env, args.obs_noise_mm / 1000.0, seed)
    return env


def evaluate_model(model, args: argparse.Namespace, case: str, seed: int):
    """Evaluate with identical deterministic start seeds and log constraints."""
    env = make_env(args, case, seed)
    rows: list[dict] = []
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
        distance_sum = 0.0
        distance_max = 0.0
        control_sum = 0.0
        control_max = 0.0
        focus_field_sum = 0.0
        delta_sum = 0.0
        delta_max = 0.0
        fov_violation_steps = 0
        fov_fraction_max = 0.0
        saturated_steps = 0
        jerky_steps = 0
        edge_steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            steps += 1
            final_distance = float(info["dist"])
            closest = min(closest, final_distance)
            distance_sum += final_distance
            distance_max = max(distance_max, final_distance)
            control_sum += float(info["control_l2"])
            control_max = max(control_max, float(info["control_l2"]))
            focus_field_sum += float(info["focus_field_norm_mt"])
            delta_sum += float(info["delta_action_l2"])
            delta_max = max(delta_max, float(info["delta_action_l2"]))
            fov_violation_steps += int(info["fov_violation"])
            fov_fraction_max = max(fov_fraction_max, float(info["fov_fraction"]))
            saturated_steps += int(float(info["control_max_abs"]) >= 0.95)
            jerky_steps += int(float(info["delta_action_l2"]) > 0.5)
            edge_steps += int(float(info["fov_fraction"]) > args.fov_start)
            success = bool(info.get("success", False))
            out_of_bounds = bool(info.get("oob", False))

        rows.append(
            {
                "episode": episode + 1,
                "constraint_case": case,
                "evaluation_seed": seed,
                "success": int(success),
                "out_of_bounds": int(out_of_bounds),
                "fov_violation_steps": int(fov_violation_steps),
                "closest_distance_m": float(closest),
                "closest_distance_mm": float(closest * 1000.0),
                "final_distance_m": float(final_distance),
                "final_distance_mm": float(final_distance * 1000.0),
                "mean_tracking_error_mm": float(distance_sum / max(steps, 1) * 1000.0),
                "max_tracking_error_mm": float(distance_max * 1000.0),
                "mean_control_l2": float(control_sum / max(steps, 1)),
                "max_control_l2": float(control_max),
                "mean_focus_field_mt": float(focus_field_sum / max(steps, 1)),
                "mean_delta_action_l2": float(delta_sum / max(steps, 1)),
                "max_delta_action_l2": float(delta_max),
                "max_fov_fraction": float(fov_fraction_max),
                "saturated_step_fraction": float(saturated_steps / max(steps, 1)),
                "jerky_step_fraction": float(jerky_steps / max(steps, 1)),
                "edge_step_fraction": float(edge_steps / max(steps, 1)),
                "steps": steps,
                "reached_threshold": int(closest <= success_threshold),
                "precision_threshold": int(closest <= precision_threshold),
            }
        )

    env.close()
    def arr(key):
        return np.asarray([row[key] for row in rows], dtype=float)

    distances = arr("closest_distance_m")
    successes = arr("success")
    reached = arr("reached_threshold")
    precision = arr("precision_threshold")
    oobs = arr("out_of_bounds")
    success_steps = [row["steps"] for row in rows if row["success"]]

    metrics = {
        "eval_episodes": len(rows),
        "eval_success_rate": float(np.mean(successes)),
        "eval_threshold_rate": float(np.mean(reached)),
        "eval_precision_rate": float(np.mean(precision)),
        "eval_oob_rate": float(np.mean(oobs)),
        "eval_fov_violation_steps_mean": float(arr("fov_violation_steps").mean()),
        "eval_fov_violation_episode_rate": float(np.mean(arr("fov_violation_steps") > 0)),
        "eval_mean_closest_distance_m": float(np.mean(distances)),
        "eval_median_closest_distance_m": float(np.median(distances)),
        "eval_std_closest_distance_m": float(np.std(distances, ddof=1)) if len(distances) > 1 else 0.0,
        "eval_mean_tracking_error_mm": float(arr("mean_tracking_error_mm").mean()),
        "eval_mean_control_l2": float(arr("mean_control_l2").mean()),
        "eval_max_control_l2": float(arr("max_control_l2").max()),
        "eval_mean_focus_field_mt": float(arr("mean_focus_field_mt").mean()),
        "eval_mean_delta_action_l2": float(arr("mean_delta_action_l2").mean()),
        "eval_max_delta_action_l2": float(arr("max_delta_action_l2").max()),
        "eval_mean_max_fov_fraction": float(arr("max_fov_fraction").mean()),
        "eval_saturated_step_fraction": float(arr("saturated_step_fraction").mean()),
        "eval_jerky_step_fraction": float(arr("jerky_step_fraction").mean()),
        "eval_edge_step_fraction": float(arr("edge_step_fraction").mean()),
        "eval_edge_episode_rate": float(np.mean(arr("edge_step_fraction") > 0)),
        "eval_mean_success_steps": float(np.mean(success_steps)) if success_steps else math.nan,
    }
    return metrics, rows


def create_model(args, env, seed: int, tensorboard_dir: Path):
    if args.algorithm == "ppo":
        from stable_baselines3 import PPO

        return PPO(
            "MlpPolicy", env, verbose=1, seed=seed, tensorboard_log=str(tensorboard_dir),
            n_steps=2048, batch_size=256, gamma=0.99, gae_lambda=0.95, ent_coef=0.0,
            learning_rate=3e-4, policy_kwargs=dict(net_arch=[128, 128]),
        )
    from stable_baselines3 import SAC

    return SAC(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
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


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def normalised_success_auc(curve_rows: list[dict], total_steps: int) -> float:
    if len(curve_rows) < 2 or total_steps <= 0:
        return math.nan
    x = np.asarray([float(row["step"]) for row in curve_rows], dtype=float)
    y = np.asarray([float(row["eval_success_rate"]) for row in curve_rows], dtype=float)
    area = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    return area / float(total_steps)


class EvaluationCallbackFactory:
    @staticmethod
    def make(args, case: str, eval_seed: int):
        from stable_baselines3.common.callbacks import BaseCallback

        class EvaluationCallback(BaseCallback):
            def __init__(self):
                super().__init__(verbose=0)
                self.next_eval = int(args.eval_freq)
                self.eval_seed = int(eval_seed)
                self.curve_rows: list[dict] = []

            def _on_step(self):
                if self.num_timesteps >= self.next_eval:
                    metrics, _ = evaluate_model(self.model, args, case, self.eval_seed)
                    row = {
                        "step": self.num_timesteps,
                        "constraint_case": case,
                        "eval_success_rate": metrics["eval_success_rate"],
                        "eval_threshold_rate": metrics["eval_threshold_rate"],
                        "eval_precision_rate": metrics["eval_precision_rate"],
                        "eval_mean_closest_distance_mm": metrics["eval_mean_closest_distance_m"] * 1000.0,
                        "eval_mean_tracking_error_mm": metrics["eval_mean_tracking_error_mm"],
                        "eval_oob_rate": metrics["eval_oob_rate"],
                        "eval_fov_violation_episode_rate": metrics["eval_fov_violation_episode_rate"],
                        "eval_mean_control_l2": metrics["eval_mean_control_l2"],
                        "eval_mean_delta_action_l2": metrics["eval_mean_delta_action_l2"],
                    }
                    self.curve_rows.append(row)
                    for key, value in row.items():
                        if key not in ("step", "constraint_case"):
                            self.logger.record(f"experiment2/{key}", value)
                    self.logger.dump(self.num_timesteps)
                    print(
                        f"[{self.num_timesteps:>7}] {case:7s} "
                        f"eval_success={100.0 * metrics['eval_success_rate']:5.1f}% "
                        f"closest={1000.0 * metrics['eval_mean_closest_distance_m']:6.1f} mm "
                        f"ctrl={metrics['eval_mean_control_l2']:.3f} "
                        f"dA={metrics['eval_mean_delta_action_l2']:.3f} "
                        f"fov={100.0 * metrics['eval_fov_violation_episode_rate']:.1f}%",
                        flush=True,
                    )
                    self.next_eval += int(args.eval_freq)
                return True

        return EvaluationCallback()


def train_one(args, case: str, seed: int, summary_rows: list[dict]) -> None:
    set_global_seed(seed)
    run_id = f"{args.algorithm}_{case}{args.suffix}_seed{seed}"
    model_path = Path(args.models_dir) / run_id
    tensorboard_dir = Path(args.tensorboard_dir)
    checkpoint_dir = Path(args.checkpoints_dir) / run_id
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(args, case, seed)
    obs, _ = env.reset(seed=seed)
    if obs.shape != env.observation_space.shape:
        raise RuntimeError(f"observation shape mismatch: {obs.shape} vs {env.observation_space.shape}")
    env.step(env.action_space.sample())
    env.reset(seed=seed)
    model = create_model(args, env, seed, tensorboard_dir)
    callback = EvaluationCallbackFactory.make(args, case, args.eval_seed)
    from stable_baselines3.common.callbacks import CheckpointCallback

    checkpoint = CheckpointCallback(
        save_freq=max(1, int(args.checkpoint_freq)),
        save_path=str(checkpoint_dir),
        name_prefix=run_id,
    )
    print(f"\n=== START {run_id}: {args.steps:,} steps ===", flush=True)
    model.learn(total_timesteps=args.steps, tb_log_name=run_id, callback=[callback, checkpoint])
    model.save(str(model_path))
    env.close()

    write_csv(Path(args.results_dir) / f"{run_id}_learning_curve.csv", callback.curve_rows)
    metrics, episode_rows = evaluate_model(model, args, case, args.eval_seed)
    write_csv(Path(args.results_dir) / f"{run_id}_episodes.csv", episode_rows)
    summary = {
        "run_id": run_id,
        "algorithm": args.algorithm,
        "constraint_case": case,
        "variant": args.suffix.strip("_") or "default",
        "obs_noise_mm": args.obs_noise_mm,
        "training_seed": seed,
        "training_steps": args.steps,
        "target_x_cm": args.target_cm[0],
        "target_y_cm": args.target_cm[1],
        "target_z_cm": args.target_cm[2],
        "spawn_min_cm": args.spawn_min_cm,
        "spawn_max_cm": args.spawn_max_cm,
        "success_threshold_cm": args.success_cm,
        "precision_cm": args.precision_cm,
        "eval_seed": args.eval_seed,
        "control_weight": args.control_weight,
        "smooth_weight": args.smooth_weight,
        "fov_weight": args.fov_weight,
        "fov_start": args.fov_start,
        "fov_oob_penalty": args.fov_oob_penalty,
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
    write_csv(Path(args.results_dir) / "experiment11_summary.csv", summary_rows)
    print(
        f"=== END {run_id}: success={100.0 * metrics['eval_success_rate']:.1f}% "
        f"oob={100.0 * metrics['eval_oob_rate']:.1f}% "
        f"closest={1000.0 * metrics['eval_mean_closest_distance_m']:.1f} mm ===",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--algorithm", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--obs-noise-mm", type=float, default=0.0, help="Gaussian sensor noise on the measured position (training and evaluation)")
    parser.add_argument("--suffix", default="", help="added to the run name, e.g. _strong, so different penalty weights do not collide")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-freq", type=int, default=100000)
    parser.add_argument("--checkpoint-freq", type=int, default=100000)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--precision-cm", type=float, default=0.5)
    parser.add_argument("--target-cm", nargs=3, type=float, default=[-5.0, -3.0, 10.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--spawn-min-cm", type=float, default=3.0)
    parser.add_argument("--spawn-max-cm", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--control-weight", type=float, default=0.02)
    parser.add_argument("--smooth-weight", type=float, default=0.01)
    parser.add_argument("--fov-weight", type=float, default=2.0)
    parser.add_argument("--fov-start", type=float, default=0.80)
    parser.add_argument("--fov-oob-penalty", type=float, default=1.0)
    parser.add_argument("--xml", default=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")))
    parser.add_argument("--models-dir", default="experiment11_models")
    parser.add_argument("--tensorboard-dir", default="experiment11_tb")
    parser.add_argument("--checkpoints-dir", default="experiment11_checkpoints")
    parser.add_argument("--results-dir", default="experiment11_results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.eval_episodes <= 0:
        raise SystemExit("--steps and --eval-episodes must be positive")
    if not (0.0 < args.spawn_min_cm <= args.spawn_max_cm):
        raise SystemExit("require 0 < --spawn-min-cm <= --spawn-max-cm")
    if not (0.0 < args.precision_cm <= args.success_cm):
        raise SystemExit("require 0 < --precision-cm <= --success-cm")
    if not (0.0 <= args.fov_start < 1.0):
        raise SystemExit("require 0 <= --fov-start < 1")

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    with (Path(args.results_dir) / "experiment10_config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    summary_rows: list[dict] = []
    for case in args.cases:
        for seed in args.seeds:
            train_one(args, case, seed, summary_rows)
    print("\nAll Experiment 11 runs complete. Results are in experiment11_results and experiment11_tb.", flush=True)


if __name__ == "__main__":
    main()

