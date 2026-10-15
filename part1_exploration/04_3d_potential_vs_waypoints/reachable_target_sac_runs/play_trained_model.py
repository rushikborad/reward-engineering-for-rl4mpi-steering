"""
Play / record a TRAINED model in the FULL-PHYSICS MPI environment (fullphys.py).

Loads a saved SAC/PPO model, runs it, prints per-episode success, and saves an
MP4 showing the microrobot (yellow) steered to the target (green).

The env file must be importable as `fullphys` (copy your full-physics file to
fullphys.py, or change ENV_MODULE below), and easy_3d.xml must be in the folder.

--------------------------------------------------------------------- USAGE
  # record 5 episodes of the PBRS model:
  py play_fullphys.py --algo sac --model sac_pbrs.zip --episodes 5 --out play_pbrs.mp4

  # record the precision model, keeping only SUCCESSFUL episodes:
  py play_fullphys.py --algo sac --model sac_prec.zip --episodes 8 --only-success --out play_prec.mp4

  # just evaluate (no video), faster:
  py play_fullphys.py --algo sac --model sac_pbrs.zip --episodes 50 --no-video
"""
import argparse
import numpy as np
import mujoco
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))  # env-path
import fullphys as FP

ENV_MODULE = FP   # change if your env file has a different name


def load_model(algo, path):
    from stable_baselines3 import SAC, PPO
    return (SAC if algo == "sac" else PPO).load(path)


def make_camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.02, 0.02, 0.06]
    cam.distance = 0.55
    cam.azimuth = 138
    cam.elevation = -20
    return cam


def run(args):
    # Force a spawn-distance band [spawn_min, spawn_max] around the target.
    # We set the env module's MIN_SPAWN_DIST and keep spawn_max below SPAWN_LIMIT
    # so the env samples on a spherical shell in that band (see _sample_spawn).
    if args.spawn_min is not None:
        ENV_MODULE.MIN_SPAWN_DIST = float(args.spawn_min)
        # spawn_max must stay just under SPAWN_LIMIT to trigger the shell branch
        if args.spawn_max >= ENV_MODULE.SPAWN_LIMIT - 1e-9:
            args.spawn_max = ENV_MODULE.SPAWN_LIMIT - 1e-3
        print(f"[spawn band] {args.spawn_min*100:.0f}–{args.spawn_max*100:.0f} cm from target")
    env = ENV_MODULE.MPIScannerEnvDist(mode="xyz", max_steps=args.maxsteps,
                                       spawn_max=args.spawn_max)
    model = load_model(args.algo, args.model)
    succ_thresh = 0.03

    renderer = None
    frames = []
    if not args.no_video:
        import imageio.v2 as imageio  # noqa
        renderer = mujoco.Renderer(env.model, args.height, args.width)
        cam = make_camera()

    n_success = 0
    dists = []
    for ep in range(args.episodes):
        obs, _ = env.reset()
        tgt = env._target_xyz.copy()
        ep_frames = []
        md = np.inf
        for i in range(args.maxsteps):
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            d = float(np.linalg.norm(tgt - env._get_ball_state()[0]))
            md = min(md, d)
            if renderer is not None and i % args.frame_every == 0:
                renderer.update_scene(env.data, camera=cam)
                ep_frames.append(renderer.render().copy())
            if term or trunc:
                break
        ok = md < succ_thresh
        n_success += int(ok)
        dists.append(md)
        print(f"ep{ep+1}: closest={md*100:.2f} cm  {'SUCCESS' if ok else 'miss'}")

        if renderer is not None:
            # hold on the final frame a moment (longer if success)
            if ep_frames:
                hold = 25 if ok else 8
                for _ in range(hold):
                    ep_frames.append(ep_frames[-1])
            if (not args.only_success) or ok:
                frames.extend(ep_frames)

    print(f"\nsuccess rate @3cm = {100*n_success/args.episodes:.1f}%  "
          f"mean closest = {np.mean(dists)*100:.2f} cm")

    if renderer is not None and frames:
        import imageio.v2 as imageio
        imageio.mimsave(args.out, frames, fps=args.fps, quality=8)
        print(f"saved {args.out}  ({len(frames)} frames)")
    elif renderer is not None:
        print("no frames to save (did every episode miss with --only-success?)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    ap.add_argument("--model", required=True, help="path to the saved .zip model")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--maxsteps", type=int, default=400)
    ap.add_argument("--spawn-max", type=float, default=0.05,
                    help="max spawn distance from target (m). Lower = easier/closer, "
                         "matches where the curriculum-trained model performs best. "
                         "0.09 = full range (hardest).")
    ap.add_argument("--spawn-min", type=float, default=None,
                    help="min spawn distance from target (m). Set e.g. 0.07 to force "
                         "only FAR spawns (>=7 cm). Combined with --spawn-max gives a band.")
    ap.add_argument("--out", default="play_fullphys.mp4")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--frame-every", type=int, default=2,
                    help="capture 1 of every N sim steps (2 = smoother, larger file)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--only-success", action="store_true",
                    help="keep only successful episodes in the video")
    ap.add_argument("--no-video", action="store_true",
                    help="evaluate only, do not render/save a video")
    args = ap.parse_args()

    try:
        run(args)
    except Exception as e:
        # ignore harmless GL teardown noise if the file was already written
        import os
        if (not args.no_video) and os.path.exists(args.out):
            print("done (render teardown ignored)")
        else:
            raise


if __name__ == "__main__":
    main()