"""
Record the trained RL agent steering the sphere to the target using ONLY the
learned policy (no waypoints, no spline). Renders several episodes to one MP4,
with a burned-in label showing the spawn distance and result.

Usage:
  py rl_render_video.py --model rl_mpi_ppo --algo ppo --episodes 6 --out rl_agent.mp4
"""
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse
import numpy as np
import mujoco
import imageio.v2 as imageio
from mpi3d_env import MPIScanner3DEnv, TARGET, MAX_STEPS_EVAL

# tiny bitmap font (subset) for labels
FONT = {
 '0':["01110","10001","10011","10101","11001","10001","01110"],
 '1':["00100","01100","00100","00100","00100","00100","01110"],
 '2':["01110","10001","00001","00010","00100","01000","11111"],
 '3':["11110","00001","00001","01110","00001","00001","11110"],
 '4':["00010","00110","01010","10010","11111","00010","00010"],
 '5':["11111","10000","11110","00001","00001","10001","01110"],
 '6':["00110","01000","10000","11110","10001","10001","01110"],
 '7':["11111","00001","00010","00100","01000","01000","01000"],
 '8':["01110","10001","10001","01110","10001","10001","01110"],
 '9':["01110","10001","10001","01111","00001","00010","01100"],
 '.':["00000","00000","00000","00000","00000","01100","01100"],
 '-':["00000","00000","00000","11111","00000","00000","00000"],
 ' ':["00000","00000","00000","00000","00000","00000","00000"],
 'c':["00000","00000","01110","10000","10000","10001","01110"],
 'm':["00000","00000","11011","10101","10101","10101","10101"],
 'R':["11110","10001","10001","11110","10100","10010","10001"],
 'L':["10000","10000","10000","10000","10000","10000","11111"],
 'H':["10001","10001","10001","11111","10001","10001","10001"],
 'I':["01110","00100","00100","00100","00100","00100","01110"],
 'T':["11111","00100","00100","00100","00100","00100","00100"],
 'M':["10001","11011","10101","10001","10001","10001","10001"],
 'S':["01110","10001","10000","01110","00001","10001","01110"],
 'E':["11111","10000","10000","11110","10000","10000","11111"],
 'P':["11110","10001","10001","11110","10000","10000","10000"],
 'O':["01110","10001","10001","10001","10001","10001","01110"],
 'A':["01110","10001","10001","11111","10001","10001","10001"],
 'G':["01110","10001","10000","10111","10001","10001","01111"],
 'N':["10001","11001","10101","10011","10001","10001","10001"],
 'D':["11110","10001","10001","10001","10001","10001","11110"],
 '/':["00001","00010","00010","00100","01000","01000","10000"],
 ':':["00000","01100","01100","00000","01100","01100","00000"],
 '#':["01010","01010","11111","01010","11111","01010","01010"],
}
def draw_text(img, text, x, y, scale=3, color=(255,255,255)):
    for ch in text:
        g = FONT.get(ch, FONT[' '])
        for r,row in enumerate(g):
            for c,b in enumerate(row):
                if b=='1':
                    img[y+r*scale:y+r*scale+scale, x+c*scale:x+c*scale+scale] = color
        x += 6*scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rl_mpi_ppo")
    ap.add_argument("--algo", choices=["ppo","sac"], default="ppo")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="rl_agent.mp4")
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--success-cm", type=float, default=2.0,
                    help="success radius in cm (e.g. 2.0, 1.0, 0.5)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    import numpy as np
    from stable_baselines3 import PPO, SAC
    from mpi3d_env import MAZE_LIMIT
    model = (PPO if args.algo=="ppo" else SAC).load(args.model)

    thr = args.success_cm / 100.0  # success radius in metres

    env = MPIScanner3DEnv(max_steps=MAX_STEPS_EVAL, seed=args.seed)
    renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(cam)
    # wide view: look at the scene centre and pull back so the whole cage,
    # coils and the full path from spawn to target stay in frame
    cam.lookat[:] = [0.0, 0.0, 0.02]
    cam.distance = 0.62
    cam.azimuth = 135
    cam.elevation = -22
    steps_per_frame = max(1, int(round(1.0/(args.fps*env.model.opt.timestep))))

    all_frames = []
    hits = 0
    for ep in range(args.episodes):
        obs,_ = env.reset()
        d0 = float(np.linalg.norm(obs[9:12])) * 100  # spawn dist cm (to_target)
        min_dist = d0/100.0
        frames = []; k = 0; done=False
        while not done and k < MAX_STEPS_EVAL:
            act,_ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            dist = info["dist"]
            min_dist = min(min_dist, dist)
            if k % steps_per_frame == 0:
                renderer.update_scene(env.data, camera=cam)
                frames.append(renderer.render().copy())
            k += 1
            # stop when the chosen threshold is reached, OOB, or episode ends
            if dist < thr or info["oob"]:
                break
            done = trunc  # keep going past env's own success stop to score any thr
        renderer.update_scene(env.data, camera=cam)
        last = renderer.render().copy()
        for _ in range(int(args.fps*0.8)): frames.append(last.copy())

        hit = min_dist < thr; hits += int(hit)
        tag = "HIT" if hit else "MISS"
        col = (90,255,90) if hit else (255,120,120)
        l1 = f"RL {args.algo.upper()}  EP {ep+1}/{args.episodes}   HITS {hits}/{ep+1}"
        l2 = f"SPAWN {d0:.1f} cm   TARGET <{args.success_cm:g} cm   {tag}"
        for fr in frames:
            draw_text(fr, l1, 18, 18, 3, (255,255,255))
            draw_text(fr, l2, 18, 52, 3, col)
        all_frames.extend(frames)
        print(f"ep {ep+1}: spawn {d0:.1f} cm  closest {min_dist*100:.2f} cm  {tag}  steps {k+1}")

    imageio.mimsave(args.out, all_frames, fps=args.fps, quality=8)
    print(f"[{args.success_cm:g} cm]  hits {hits}/{args.episodes} "
          f"= {100*hits/args.episodes:.1f}%   frames {len(all_frames)}   saved {args.out}")


if __name__ == "__main__":
    main()