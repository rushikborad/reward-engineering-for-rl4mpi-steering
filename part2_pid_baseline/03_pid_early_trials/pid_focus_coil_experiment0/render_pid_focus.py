"""Render PID control episodes from the focus-coil MuJoCo environment."""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

import mpi3d_focus_env as env_module
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from pid_controller import PID3D


def render_pid(args):
    env = env_module.MPI3DBookEnv(
        max_steps=args.maxsteps,
        success_thresh=args.success_cm / 100.0,
        target=np.asarray(args.target_cm, dtype=float) / 100.0,
        seed=args.seed,
    )
    env.set_spawn_range(args.spawn_min_mm / 1000.0,
                        args.spawn_max_mm / 1000.0)
    model = env.model
    data = env.data
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, "book_focus_overview")
    camera = "book_focus_overview" if camera_id >= 0 else None
    controller = PID3D(kp=args.kp, ki=args.ki, kd=args.kd,
                       brake=args.brake)

    sphere_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    target_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "target")
    target_geom_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    base_size = model.geom_size[target_geom_id].copy()
    base_rgba = model.geom_rgba[target_geom_id].copy()

    output = Path(args.out).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output), fps=args.fps, codec="libx264",
                                quality=8, macro_block_size=None)
    reached = 0
    try:
        for episode in range(args.episodes):
            env.reset(seed=args.seed + episode)
            controller.reset()
            closest_distance = np.inf
            success = False
            last_frame = None

            for _ in range(args.maxsteps):
                position = env._pos()
                velocity = env._vel()
                error = env._target - position
                distance = float(np.linalg.norm(error))
                closest_distance = min(closest_distance, distance)
                if distance < args.success_cm / 100.0:
                    ffp_command = env._target
                else:
                    ffp_command = env._target + controller(
                        error, velocity, distance)
                action = np.clip(
                    (ffp_command - env_module.FIELD_CENTER)
                    / env_module.FOCUS_REACH_AXIS,
                    -1.0, 1.0,
                ).astype(np.float32)
                _, _, terminated, truncated, info = env.step(action)
                success = success or info.get("success", False)

                robot_world = data.xpos[sphere_id].copy()
                target_world = data.xpos[target_id].copy()
                world_distance = float(np.linalg.norm(robot_world - target_world))
                near = world_distance < args.success_cm / 100.0
                model.geom_rgba[target_geom_id] = (
                    [1.0, 1.0, 0.15, 1.0] if near else base_rgba)
                model.geom_size[target_geom_id] = (
                    base_size * 1.6 if near else base_size)
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                last_frame = renderer.render().copy()
                writer.append_data(last_frame)
                if terminated or truncated:
                    break

            reached += int(success)
            if last_frame is not None:
                for _ in range(12):
                    writer.append_data(last_frame)
            print(f"ep{episode + 1:2d}: closest={closest_distance * 1000:.1f} mm  "
                  f"{'SUCCESS' if success else 'miss'}", flush=True)
    finally:
        model.geom_size[target_geom_id] = base_size
        model.geom_rgba[target_geom_id] = base_rgba
        writer.close()
        renderer.close()
        env.close()

    print(f"saved {output.name} ({reached}/{args.episodes} reached)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--maxsteps", type=int, default=400)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--target-cm", type=float, nargs=3,
                        default=(2.0, 2.0, 10.0), metavar=("X", "Y", "Z"))
    parser.add_argument("--spawn-min-mm", type=float, default=60.0)
    parser.add_argument("--spawn-max-mm", type=float, default=100.0)
    parser.add_argument("--kp", type=float, default=1.4)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.8)
    parser.add_argument("--brake", type=float, default=2.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--out", default="pid_focus_60_100mm.mp4")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    render_pid(args)


if __name__ == "__main__":
    main()
