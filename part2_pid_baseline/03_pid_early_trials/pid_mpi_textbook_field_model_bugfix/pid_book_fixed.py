"""
Classical PID baseline for mpi3d_book_env_fixed.

The environment action is a commanded field-free-point position:
    action = (ffp_command - FIELD_CENTER) / REACH_MAX

This evaluates a PID controller; it does not train a neural network. The
optional spawn range is useful for comparing the controller with the far-start
render (for example, 60-100 mm from the target).
"""
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse
import numpy as np
import mpi3d_book_env_fixed as E


class PID3D:
    def __init__(self, kp=1.4, ki=0.0, kd=0.8, dt=1.0,
                 i_clamp=0.05, brake=2.0, brake_gate=0.02):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt
        self.i_clamp = i_clamp
        self.brake = brake
        self.brake_gate = brake_gate
        self.reset()

    def reset(self):
        self.integ = np.zeros(3)
        self.prev = None

    def __call__(self, error, velocity, distance):
        self.integ += error * self.dt
        self.integ = np.clip(self.integ, -self.i_clamp, self.i_clamp)
        derivative = np.zeros(3) if self.prev is None else (error - self.prev) / self.dt
        self.prev = error.copy()
        output = self.kp * error + self.ki * self.integ + self.kd * derivative
        if distance < self.brake_gate:
            output -= self.brake * velocity
        return output


def run_episode(env, pid, max_steps, success_threshold):
    env.reset()
    pid.reset()
    target = env._target.copy()
    minimum_distance = np.inf
    success = False

    for _ in range(max_steps):
        position = env._pos()
        velocity = env._vel()
        error = target - position
        distance = float(np.linalg.norm(error))
        minimum_distance = min(minimum_distance, distance)

        if distance < success_threshold:
            ffp_command = target
        else:
            ffp_command = target + pid(error, velocity, distance)

        action = np.clip(
            (ffp_command - E.FIELD_CENTER) / E.REACH_MAX, -1, 1
        ).astype(np.float32)
        _, _, terminated, truncated, info = env.step(action)
        success = success or info.get("success", False)
        if terminated or truncated:
            break

    return minimum_distance, success


def evaluate(args, kp=None, ki=None, kd=None, verbose=True):
    env = E.MPI3DBookEnv(
        max_steps=args.maxsteps,
        success_thresh=args.success_cm / 100.0,
        seed=args.seed,
    )
    if args.spawn_min_mm is not None or args.spawn_max_mm is not None:
        spawn_min = args.spawn_min_mm if args.spawn_min_mm is not None else 10.0
        spawn_max = args.spawn_max_mm if args.spawn_max_mm is not None else 60.0
        env.set_spawn_range(spawn_min / 1000.0, spawn_max / 1000.0)

    pid = PID3D(
        kp=args.kp if kp is None else kp,
        ki=args.ki if ki is None else ki,
        kd=args.kd if kd is None else kd,
        brake=args.brake,
    )
    minimum_distances = []
    successes = 0
    for episode in range(args.episodes):
        distance, success = run_episode(
            env, pid, args.maxsteps, args.success_cm / 100.0
        )
        minimum_distances.append(distance)
        successes += int(success)
        if verbose and episode < 8:
            status = "SUCCESS" if success else "miss"
            print(f"  ep{episode + 1}: closest={distance * 1000:.1f} mm  {status}")

    distances = np.asarray(minimum_distances)
    return {
        f"succ@{args.success_cm:g}cm": 100 * successes / args.episodes,
        "mean_closest_mm": float(np.mean(distances) * 1000),
        "median_closest_mm": float(np.median(distances) * 1000),
        "prec@1cm": float(np.mean(distances < 0.01) * 100),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--maxsteps", type=int, default=400)
    parser.add_argument("--kp", type=float, default=1.4)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.8)
    parser.add_argument("--brake", type=float, default=2.0)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--spawn-min-mm", type=float)
    parser.add_argument("--spawn-max-mm", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()

    if args.grid:
        gains = [(1.0, 0, 0.4), (1.4, 0, 0.8), (2.0, 0, 1.0),
                 (1.4, 0.2, 0.8), (3.0, 0, 1.5), (1.0, 0.1, 0.3)]
        key = f"succ@{args.success_cm:g}cm"
        best = None
        print("Grid search (PID in fixed book environment):")
        for kp, ki, kd in gains:
            result = evaluate(args, kp, ki, kd, verbose=False)
            print(f"  kp={kp:>3} ki={ki:>3} kd={kd:>3} -> "
                  f"{key}={result[key]:.0f}%  "
                  f"mean={result['mean_closest_mm']:.1f} mm")
            if best is None or result[key] > best[1][key]:
                best = ((kp, ki, kd), result)
        print(f"\nBEST gains={best[0]}  {list(best[1].items())}")
        return

    print(f"PID in fixed book env: kp={args.kp} ki={args.ki} "
          f"kd={args.kd} brake={args.brake}")
    result = evaluate(args)
    print(f"\n===== PID in fixed book environment ({args.episodes} episodes) =====")
    for key, value in result.items():
        suffix = "%" if "succ" in key or "prec" in key else " mm"
        print(f"  {key:<18} = {value:.1f}{suffix}")


if __name__ == "__main__":
    main()
