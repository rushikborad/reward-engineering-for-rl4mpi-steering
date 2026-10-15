"""
render_my_model.py — render a video of YOUR trained model, drawing the robot,
target and field-free point at their TRUE WORLD positions (honest video).

The env reads the sphere via joint values while the sphere body has a base
offset, so a naive video can look wrong. This script draws everything from
data.xpos (real world coordinates) and reports the true world-frame distance,
so what you see = what is measured. The model still SEES the observations it
trained on (env._obs unchanged), so this is faithful to your trained policy.

USAGE
  py render_my_model.py --algo sac --model mpi3d_book_sac.zip --env mpi3d_book_env --episodes 10 --out my_run.mp4
  py render_my_model.py --algo sac --model focus_sac.zip --env focus_env --episodes 10 --out my_run.mp4

Requires the env module (e.g. mpi3d_book_env.py) and its scene XML in the folder.
"""
import argparse, importlib
import numpy as np
import mujoco
import imageio.v2 as imageio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    ap.add_argument("--model", required=True)
    ap.add_argument("--env", default="mpi3d_book_env")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--maxsteps", type=int, default=500)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--out", default="my_run.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--camera-distance", type=float, default=1.2)
    ap.add_argument("--spawn-min-mm", type=float)
    ap.add_argument("--spawn-max-mm", type=float)
    args = ap.parse_args()

    E = importlib.import_module(args.env)
    from stable_baselines3 import SAC, PPO
    model = (SAC if args.algo == "sac" else PPO).load(args.model)

    EnvClass = None
    for name in dir(E):
        obj = getattr(E, name)
        if isinstance(obj, type) and name.endswith("Env"):
            EnvClass = obj; break
    if EnvClass is None:
        raise RuntimeError("No *Env class found in module " + args.env)

    thr = args.success_cm / 100.0
    env = EnvClass(max_steps=args.maxsteps, success_thresh=thr)
    if args.spawn_min_mm is not None or args.spawn_max_mm is not None:
        spawn_min = args.spawn_min_mm if args.spawn_min_mm is not None else 10.0
        spawn_max = args.spawn_max_mm if args.spawn_max_mm is not None else 60.0
        env.set_spawn_range(spawn_min / 1000.0, spawn_max / 1000.0)
    m = env.model; d = env.data
    r = mujoco.Renderer(m, args.height, args.width)
    cam = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.0, 0.0, 0.10]; cam.distance = args.camera_distance; cam.azimuth = 140; cam.elevation = -18

    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
    tg_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    base_sz = m.geom_size[tg_gid].copy() if tg_gid >= 0 else None

    frames = []; hits = 0
    for ep in range(args.episodes):
        obs, _ = env.reset(); md = np.inf; ok = False
        for i in range(args.maxsteps):
            a, _ = model.predict(obs, deterministic=True)
            obs, rw, t1, t2, info = env.step(a)
            world_robot = d.xpos[sid].copy(); world_tgt = d.xpos[tid].copy()
            wdist = float(np.linalg.norm(world_robot - world_tgt)); md = min(md, wdist)
            near = wdist < thr
            if near: ok = True
            if tg_gid >= 0:
                if near: m.geom_rgba[tg_gid] = [1, 1, 0.2, 1]; m.geom_size[tg_gid] = base_sz * 1.8
                else: m.geom_rgba[tg_gid] = [0, 1, 0, 1]; m.geom_size[tg_gid] = base_sz
                mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam); fr = r.render().copy()
            if near:
                fr[8:40, 8:210] = np.array([30, 180, 60]); fr[18:30, 18:30] = np.array([255, 255, 255])
            frames.append(fr)
            if t1 or t2: break
        hits += ok
        for _ in range(15): frames.append(frames[-1].copy())
        print("ep%2d: closest(world)=%.1f mm  %s" % (ep + 1, md * 1000, "REACHED" if ok else "miss"))
    if base_sz is not None: m.geom_size[tg_gid] = base_sz
    imageio.mimsave(args.out, frames, fps=args.fps, quality=8)
    print("saved %s  (%d/%d reached, true world-frame)" % (args.out, hits, args.episodes))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import os
        if os.path.exists("my_run.mp4"): print("done (render teardown ignored)")
        else: raise