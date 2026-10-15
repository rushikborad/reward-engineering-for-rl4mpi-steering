"""Render an honest world-frame MP4 of a trained focus-field SAC/PPO policy.

The video uses easy_3d_focus_coils.xml through MPI3DBookEnv and selects the
book_focus_overview camera, so all three focus-coil pairs remain visible.
"""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
from pathlib import Path
import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np

from mpi3d_focus_env import MPI3DBookEnv


def render_model(model, episodes=10, max_steps=400, success_thresh=0.02,
                 target=(0.02, 0.02, 0.10), spawn_min=0.01, spawn_max=0.06,
                 out="easy_3d_focus_coil_sac.mp4", width=960, height=720,
                 fps=25, seed=2000):
    """Evaluate *model* and stream rendered frames directly to an MP4 file."""
    env = MPI3DBookEnv(max_steps=max_steps, success_thresh=success_thresh,
                       target=target, seed=seed)
    env.set_spawn_range(spawn_min, spawn_max)
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, height=height, width=width)

    camera_id = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_CAMERA, "book_focus_overview")
    if camera_id < 0:
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [0.0, 0.0, 0.10]
        camera.distance = 1.35
        camera.azimuth = 140
        camera.elevation = -18
    else:
        camera = "book_focus_overview"

    sphere_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    target_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
    target_geom_id = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    base_size = m.geom_size[target_geom_id].copy()
    base_rgba = m.geom_rgba[target_geom_id].copy()

    out_path = Path(out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264",
                                quality=8, macro_block_size=None)
    reached = 0
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            minimum_distance = np.inf
            success = False
            last_frame = None

            for _ in range(max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)

                robot_world = d.xpos[sphere_id].copy()
                target_world = d.xpos[target_id].copy()
                world_distance = float(np.linalg.norm(robot_world-target_world))
                minimum_distance = min(minimum_distance, world_distance)
                near = world_distance < success_thresh
                success = success or near

                m.geom_rgba[target_geom_id] = (
                    [1.0, 1.0, 0.15, 1.0] if near else base_rgba)
                m.geom_size[target_geom_id] = base_size*(1.6 if near else 1.0)
                mujoco.mj_forward(m, d)
                renderer.update_scene(d, camera=camera)
                last_frame = renderer.render().copy()
                writer.append_data(last_frame)
                if terminated or truncated:
                    break

            reached += int(success)
            if last_frame is not None:
                for _ in range(12):
                    writer.append_data(last_frame)
            print(f"ep{episode+1:2d}: closest(world)="
                  f"{minimum_distance*1000:.1f} mm  "
                  f"{'REACHED' if success else 'miss'}", flush=True)
    finally:
        m.geom_size[target_geom_id] = base_size
        m.geom_rgba[target_geom_id] = base_rgba
        writer.close()
        renderer.close()
        env.close()

    print(f"saved {out_path.name}  ({reached}/{episodes} reached, "
          "true world-frame)", flush=True)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    parser.add_argument("--model", default="mpi3d_focus_sac.zip")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--maxsteps", type=int, default=400)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--target-cm", type=float, nargs=3,
                        metavar=("X", "Y", "Z"), default=(2.0, 2.0, 10.0))
    parser.add_argument("--spawn-min-cm", type=float, default=1.0)
    parser.add_argument("--spawn-max-cm", type=float, default=6.0)
    parser.add_argument("--out", default="easy_3d_focus_coil_sac.mp4")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2000)
    args = parser.parse_args()

    from stable_baselines3 import PPO, SAC
    model = (SAC if args.algo == "sac" else PPO).load(args.model)
    render_model(
        model=model, episodes=args.episodes, max_steps=args.maxsteps,
        success_thresh=args.success_cm/100.0,
        target=np.asarray(args.target_cm, dtype=float)/100.0,
        spawn_min=args.spawn_min_cm/100.0,
        spawn_max=args.spawn_max_cm/100.0,
        out=args.out, width=args.width, height=args.height, fps=args.fps,
        seed=args.seed)


if __name__ == "__main__":
    main()
