"""Render a video of the classical PID controller in the fixed book environment."""
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse
import numpy as np
import mujoco
import imageio.v2 as imageio

import mpi3d_book_env_fixed as E
from pid_book_fixed import PID3D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--maxsteps", type=int, default=400)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--spawn-min-mm", type=float, default=60.0)
    parser.add_argument("--spawn-max-mm", type=float, default=100.0)
    parser.add_argument("--kp", type=float, default=1.4)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.8)
    parser.add_argument("--brake", type=float, default=2.0)
    parser.add_argument("--out", default="pid_60_to_100mm.mp4")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--camera-distance", type=float, default=1.2)
    args = parser.parse_args()

    threshold = args.success_cm / 100.0
    env = E.MPI3DBookEnv(max_steps=args.maxsteps, success_thresh=threshold)
    env.set_spawn_range(args.spawn_min_mm / 1000.0, args.spawn_max_mm / 1000.0)
    pid = PID3D(args.kp, args.ki, args.kd, brake=args.brake)

    model, data = env.model, env.data
    renderer = mujoco.Renderer(model, args.height, args.width)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.0, 0.0, 0.10]
    camera.distance = args.camera_distance
    camera.azimuth = 140
    camera.elevation = -18

    sphere_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    target_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    base_size = model.geom_size[target_geom_id].copy()

    frames = []
    reached = 0
    for episode in range(args.episodes):
        env.reset()
        pid.reset()
        target = env._target.copy()
        minimum_distance = np.inf
        success = False

        for _ in range(args.maxsteps):
            position = env._pos()
            velocity = env._vel()
            error = target - position
            distance = float(np.linalg.norm(error))
            minimum_distance = min(minimum_distance, distance)
            if distance < threshold:
                ffp_command = target
            else:
                ffp_command = target + pid(error, velocity, distance)
            action = np.clip(
                (ffp_command - E.FIELD_CENTER) / E.REACH_MAX, -1, 1
            ).astype(np.float32)
            _, _, terminated, truncated, info = env.step(action)
            success = success or info.get("success", False)

            world_robot = data.xpos[sphere_id].copy()
            world_target = data.xpos[target_id].copy()
            near = np.linalg.norm(world_robot - world_target) < threshold
            if target_geom_id >= 0:
                model.geom_rgba[target_geom_id] = [1, 1, 0.2, 1] if near else [0, 1, 0, 1]
                model.geom_size[target_geom_id] = base_size * (1.8 if near else 1.0)
                mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render().copy())
            if terminated or truncated:
                break

        reached += int(success)
        for _ in range(15):
            frames.append(frames[-1].copy())
        print(f"ep{episode + 1:2d}: closest(world)={minimum_distance * 1000:.1f} mm  "
              f"{'REACHED' if success else 'miss'}")

    model.geom_size[target_geom_id] = base_size
    imageio.mimsave(args.out, frames, fps=args.fps, quality=8)
    print(f"saved {args.out}  ({reached}/{args.episodes} reached, PID)")


if __name__ == "__main__":
    main()
