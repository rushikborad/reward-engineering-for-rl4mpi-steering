"""Evaluate a classical PID controller in the focus-coil environment."""
import argparse

import numpy as np

import mpi3d_focus_env as env_module


class PID3D:
    def __init__(self, kp=1.4, ki=0.0, kd=0.8, dt=1.0,
                 i_clamp=0.05, brake=2.0, brake_gate=0.02):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.i_clamp = i_clamp
        self.brake = brake
        self.brake_gate = brake_gate
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.previous_error = None

    def __call__(self, error, velocity, distance):
        self.integral += error * self.dt
        self.integral = np.clip(self.integral, -self.i_clamp, self.i_clamp)
        if self.previous_error is None:
            derivative = np.zeros(3)
        else:
            derivative = (error - self.previous_error) / self.dt
        self.previous_error = error.copy()
        output = (self.kp * error + self.ki * self.integral
                  + self.kd * derivative)
        if distance < self.brake_gate:
            output -= self.brake * velocity
        return output


def run_episode(env, controller, max_steps, success_threshold):
    env.reset()
    controller.reset()
    target = env._target.copy()
    closest_distance = np.inf
    success = False

    for _ in range(max_steps):
        position = env._pos()
        velocity = env._vel()
        error = target - position
        distance = float(np.linalg.norm(error))
        closest_distance = min(closest_distance, distance)

        if distance < success_threshold:
            ffp_command = target
        else:
            ffp_command = target + controller(error, velocity, distance)

        action = np.clip(
            (ffp_command - env_module.FIELD_CENTER) / env_module.FOCUS_REACH_AXIS,
            -1.0, 1.0,
        ).astype(np.float32)
        _, _, terminated, truncated, info = env.step(action)
        success = success or info.get("success", False)
        if terminated or truncated:
            break

    return closest_distance, success


def evaluate(args):
    env = env_module.MPI3DBookEnv(
        max_steps=args.maxsteps,
        success_thresh=args.success_cm / 100.0,
        target=np.asarray(args.target_cm, dtype=float) / 100.0,
        seed=args.seed,
    )
    env.set_spawn_range(args.spawn_min_mm / 1000.0,
                        args.spawn_max_mm / 1000.0)
    controller = PID3D(kp=args.kp, ki=args.ki, kd=args.kd,
                       brake=args.brake)

    closest_distances = []
    successes = 0
    try:
        for episode in range(args.episodes):
            distance, success = run_episode(
                env, controller, args.maxsteps, args.success_cm / 100.0)
            closest_distances.append(distance)
            successes += int(success)
            print(f"ep{episode + 1:2d}: closest={distance * 1000:.1f} mm  "
                  f"{'SUCCESS' if success else 'miss'}", flush=True)
    finally:
        env.close()

    distances = np.asarray(closest_distances)
    print(f"\n===== PID result ({args.episodes} episodes) =====")
    print(f"success@{args.success_cm:g}cm: "
          f"{100 * successes / args.episodes:.1f}%")
    print(f"precision@1cm: {100 * np.mean(distances < 0.01):.1f}%")
    print(f"mean closest distance: {1000 * np.mean(distances):.1f} mm")
    print(f"median closest distance: {1000 * np.median(distances):.1f} mm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--maxsteps", type=int, default=400)
    parser.add_argument("--kp", type=float, default=1.4)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.8)
    parser.add_argument("--brake", type=float, default=2.0)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--target-cm", type=float, nargs=3,
                        default=(2.0, 2.0, 10.0),
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--spawn-min-mm", type=float, default=60.0)
    parser.add_argument("--spawn-max-mm", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not 0 < args.spawn_min_mm <= args.spawn_max_mm <= 100:
        parser.error("spawn range must satisfy 0 < min <= max <= 100 mm")
    evaluate(args)


if __name__ == "__main__":
    main()
