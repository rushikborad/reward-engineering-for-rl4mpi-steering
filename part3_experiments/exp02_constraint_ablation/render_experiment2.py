"""Render a trained Experiment 2 policy with visible focus-field coils."""

from __future__ import annotations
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

from experiment2_env import Experiment2Env


def render_model(model, case="all", episodes=10, max_steps=400,
                 success_thresh=0.02, target=(-0.02, -0.05, 0.10),
                 spawn_min=0.03, spawn_max=0.10, out="experiment2.mp4",
                 width=960, height=720, fps=25, seed=2000):
    env = Experiment2Env(max_steps=max_steps, success_thresh=success_thresh,
                         target=target, constraint_case=case, seed=seed)
    env.set_spawn_range(spawn_min, spawn_max)
    m, d = env.model, env.data
    renderer = mujoco.Renderer(m, height=height, width=width)
    camera_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA,
                                  "book_focus_overview")
    if camera_id >= 0:
        camera = "book_focus_overview"
    else:
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [0.0, 0.0, 0.10]
        camera.distance = 1.35
        camera.azimuth = 140
        camera.elevation = -18
    sphere_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    target_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
    target_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM,
                                       "target_geom")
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
            closest = np.inf
            success = False
            ctrl = []
            delta = []
            fov_steps = 0
            last_frame = None
            for _ in range(max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                robot_world = d.xpos[sphere_id].copy()
                target_world = d.xpos[target_id].copy()
                dist = float(np.linalg.norm(robot_world - target_world))
                closest = min(closest, dist)
                success = success or bool(info.get("success", False))
                ctrl.append(float(info["control_l2"]))
                delta.append(float(info["delta_action_l2"]))
                fov_steps += int(info["fov_violation"])
                near = dist <= success_thresh
                m.geom_rgba[target_geom_id] = [1.0, 1.0, 0.15, 1.0] if near else base_rgba
                m.geom_size[target_geom_id] = base_size * (1.6 if near else 1.0)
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
            print(f"ep{episode + 1:2d}: closest={closest * 1000:.1f} mm "
                  f"{'REACHED' if success else 'miss'} "
                  f"ctrl={np.mean(ctrl):.3f} dA={np.mean(delta):.3f} "
                  f"fov_steps={fov_steps}", flush=True)
    finally:
        m.geom_size[target_geom_id] = base_size
        m.geom_rgba[target_geom_id] = base_rgba
        writer.close()
        renderer.close()
        env.close()
    print(f"saved {out_path.name} ({reached}/{episodes} reached)", flush=True)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--case", choices=Experiment2Env.VALID_CASES, default="all")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--maxsteps", type=int, default=400)
    parser.add_argument("--success-cm", type=float, default=2.0)
    parser.add_argument("--target-cm", type=float, nargs=3, default=(-2.0, -5.0, 10.0))
    parser.add_argument("--spawn-min-cm", type=float, default=3.0)
    parser.add_argument("--spawn-max-cm", type=float, default=10.0)
    parser.add_argument("--out", default="experiment2.mp4")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2000)
    args = parser.parse_args()
    from stable_baselines3 import SAC
    model = SAC.load(args.model)
    render_model(
        model, case=args.case, episodes=args.episodes, max_steps=args.maxsteps,
        success_thresh=args.success_cm / 100.0,
        target=np.asarray(args.target_cm, dtype=float) / 100.0,
        spawn_min=args.spawn_min_cm / 100.0, spawn_max=args.spawn_max_cm / 100.0,
        out=args.out, width=args.width, height=args.height, fps=args.fps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
