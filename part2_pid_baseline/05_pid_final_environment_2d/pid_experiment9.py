"""PID baseline in the Experiment 9 environment (same target, spawns and 100 evaluation starts).

    py pid_experiment9.py --episodes 100

Uses the PID from pid_controller.py in the 2D focus-coil environment (Experiment 9), so starts are never
outside the workspace and the 100 start points are the same as for every trained reward
(evaluation seed 10000). Writes experiment9_results/pid_episodes.csv and prints a summary.
"""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import argparse, csv, math
from pathlib import Path
import numpy as np
import mpi3d_focus_env as base
from experiment9_env import Experiment9Env
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from pid_controller import PID3D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--eval-seed", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--precision-cm", type=float, default=0.5)
    ap.add_argument("--target-cm", nargs=3, type=float, default=[-2.0, -5.0, 10.0])
    ap.add_argument("--spawn-min-cm", type=float, default=3.0)
    ap.add_argument("--spawn-max-cm", type=float, default=10.0)
    ap.add_argument("--kp", type=float, default=1.4)
    ap.add_argument("--kd", type=float, default=0.8)
    ap.add_argument("--xml", default=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")))
    ap.add_argument("--results-dir", default="experiment9_results")
    a = ap.parse_args()
    thr, pthr = a.success_cm / 100.0, a.precision_cm / 100.0
    env = Experiment9Env(xml=a.xml, reward_type="dense", success_thresh=thr, target=np.asarray(a.target_cm) / 100.0,
                         max_steps=a.max_steps, seed=a.eval_seed)
    env.set_spawn_range(a.spawn_min_cm / 100.0, a.spawn_max_cm / 100.0)
    pid = PID3D(kp=a.kp, kd=a.kd)
    rows = []
    for ep in range(a.episodes):
        env.reset(seed=a.eval_seed + ep); pid.reset()
        closest, success, oob, steps = math.inf, False, False, 0
        for _ in range(a.max_steps):
            pos, vel = env._pos(), env._vel()
            err = env._target - pos; dist = float(np.linalg.norm(err))
            closest = min(closest, dist)
            cmd = env._target if dist < thr * 1.5 else env._target + pid(err, vel, dist)
            act = np.clip((cmd - base.FIELD_CENTER) / base.FOCUS_REACH_AXIS, -1, 1).astype(np.float32)[:2]   # 2D: only the x and y channels
            _, _, term, trunc, info = env.step(act); steps += 1
            closest = min(closest, float(info["dist"]))
            success = bool(info["success"]); oob = bool(info["oob"])
            if term or trunc: break
        rows.append({"episode": ep + 1, "success": int(success), "out_of_bounds": int(oob),
                     "closest_distance_mm": closest * 1000.0, "reached_threshold": int(closest <= thr),
                     "precision_threshold": int(closest <= pthr), "steps": steps})
    out = Path(a.results_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / "pid_episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    d = np.array([r["closest_distance_mm"] for r in rows])
    print(f"PID ({a.episodes} episodes): success@{a.success_cm:g}cm = {100*np.mean([r['success'] for r in rows]):.1f}%  "
          f"precision@{a.precision_cm:g}cm = {100*np.mean([r['precision_threshold'] for r in rows]):.1f}%  "
          f"OOB = {100*np.mean([r['out_of_bounds'] for r in rows]):.1f}%  mean closest = {d.mean():.1f} mm")


if __name__ == "__main__":
    main()
