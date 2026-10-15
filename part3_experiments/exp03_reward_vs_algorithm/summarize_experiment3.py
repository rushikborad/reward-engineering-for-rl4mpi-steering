"""Aggregate Experiment 3 summary rows by algorithm and reward type."""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev


def as_float(row, key):
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def average(rows, key):
    values = [as_float(row, key) for row in rows]
    values = [v for v in values if math.isfinite(v)]
    return mean(values) if values else math.nan


def spread(rows, key):
    values = [as_float(row, key) for row in rows]
    values = [v for v in values if math.isfinite(v)]
    return stdev(values) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="experiment3_results")
    args = parser.parse_args()
    source = Path(args.results_dir) / "experiment3_summary.csv"
    if not source.exists():
        raise SystemExit(f"Missing {source}. Run training first.")

    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups = {}
    for row in rows:
        groups.setdefault((row["algorithm"], row["reward_type"]), []).append(row)

    fields = [
        "algorithm", "reward_type", "runs", "success_mean", "success_sd",
        "precision_mean", "closest_mm_mean", "closest_mm_sd", "oob_mean",
        "steps_to_80_mean", "auc_mean",
    ]
    output = []
    for (algorithm, reward), group in sorted(groups.items()):
        output.append({
            "algorithm": algorithm,
            "reward_type": reward,
            "runs": len(group),
            "success_mean": average(group, "eval_success_rate"),
            "success_sd": spread(group, "eval_success_rate"),
            "precision_mean": average(group, "eval_precision_rate"),
            "closest_mm_mean": average(group, "eval_mean_closest_distance_m") * 1000.0,
            "closest_mm_sd": spread(group, "eval_mean_closest_distance_m") * 1000.0,
            "oob_mean": average(group, "eval_oob_rate"),
            "steps_to_80_mean": average(group, "steps_to_80pct_success"),
            "auc_mean": average(group, "success_curve_auc"),
        })

    destination = Path(args.results_dir) / "experiment3_group_summary.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

    print("algorithm reward runs success precision closest_mm oob steps80 auc")
    for row in output:
        print(
            f"{row['algorithm']:>3s} {row['reward_type']:>6s} {int(row['runs']):>4d} "
            f"{100*row['success_mean']:7.1f}% {100*row['precision_mean']:9.1f}% "
            f"{row['closest_mm_mean']:10.2f} {100*row['oob_mean']:5.1f}% "
            f"{row['steps_to_80_mean']:7.0f} {row['auc_mean']:.4f}"
        )
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
