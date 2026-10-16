import csv
import math
import sys
from pathlib import Path

import numpy as np

PART2 = Path(__file__).resolve().parent
sys.path.insert(0, str(PART2))
from pid_controller import PID3D


def run_episode(env, base, pid, seed, thr, max_steps, hold_steps=0, sensor_noise_cm=0.0):
    env.reset(seed=seed)
    pid.reset()
    rng = np.random.default_rng(seed + 777)
    sigma = sensor_noise_cm / 100.0
    closest = math.inf
    success = False
    oob = False
    steps = 0
    reached = False
    hold_d, prev = [], None
    act_norm, d_act = [], []
    for t in range(max_steps + hold_steps):
        pos, vel = env._pos(), env._vel()
        if sigma > 0.0:
            pos = pos + rng.normal(0.0, sigma, size=3)
            vel = vel + rng.normal(0.0, 4.0 * sigma, size=3)
        err = env._target - pos
        dist = float(np.linalg.norm(err))
        cmd = env._target if dist < thr * 1.5 else env._target + pid(err, vel, dist)
        act = np.clip((cmd - base.FIELD_CENTER) / base.FOCUS_REACH_AXIS, -1, 1).astype(np.float32)
        _, _, term, trunc, info = env.step(act)
        steps += 1
        d_true = float(info["dist"])
        closest = min(closest, d_true)
        success = bool(info["success"])
        oob = bool(info["oob"])
        act_norm.append(float(np.linalg.norm(act)))
        if prev is not None:
            d_act.append(float(np.linalg.norm(act - prev)))
        prev = act.copy()
        if hold_steps:
            if not reached and d_true < thr:
                reached = True
            if reached:
                hold_d.append(d_true)
                if len(hold_d) >= hold_steps:
                    break
            if oob or (not reached and t >= max_steps - 1):
                break
        elif term or trunc:
            break
    return dict(success=int(success), out_of_bounds=int(oob), closest_distance_mm=closest * 1000.0,
                steps=steps, mean_action_norm=float(np.mean(act_norm)),
                mean_delta_action=float(np.mean(d_act)) if d_act else 0.0,
                reached=int(reached), hold=np.asarray(hold_d))


def summarise(rows, max_steps):
    ok = [r["steps"] for r in rows if r["success"]]
    d = np.array([r["closest_distance_mm"] for r in rows])
    return dict(episodes=len(rows),
                success_rate=float(np.mean([r["success"] for r in rows])),
                oob_rate=float(np.mean([r["out_of_bounds"] for r in rows])),
                mean_steps_successful=float(np.mean(ok)) if ok else float("nan"),
                mean_closest_mm=float(d.mean()),
                median_closest_mm=float(np.median(d)),
                mean_action_norm=float(np.mean([r["mean_action_norm"] for r in rows])),
                mean_delta_action=float(np.mean([r["mean_delta_action"] for r in rows])))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
