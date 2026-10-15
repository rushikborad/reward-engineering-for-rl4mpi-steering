"""
Record ONE PID reaching episode from the 'easy' 3D scene to an MP4.

Uses MuJoCo's offscreen Renderer (no display needed) + imageio/ffmpeg.

Run:
  py record_video.py --seed 3 --out run.mp4
  py record_video.py --seed 3 --out run.mp4 --width 1280 --height 720 --fps 60
"""
import argparse
import numpy as np
import mujoco
import imageio.v2 as imageio

M = 0.01
TARGET_CM   = np.array([-5.0, -5.0, 5.0])
R_SPHERE_CM = 0.6
R_TARGET_CM = 0.5
TOUCH_CM    = R_SPHERE_CM + R_TARGET_CM
DIST_MIN_CM, DIST_MAX_CM = 7.0, 14.0
WAYPOINT_STEP = 2.0
KP, KI, KD = 40.0, 2.0, 8.0
CTRL_CLIP = 1.0
MAX_STEPS = 8000
WP_REACH_CM = 1.0


def random_spawn(rng):
    v = rng.normal(size=3); v /= np.linalg.norm(v)
    d = rng.uniform(DIST_MIN_CM, DIST_MAX_CM)
    return TARGET_CM + v * d, d


def waypoints(spawn_cm, target_cm, step_cm=WAYPOINT_STEP):
    seg = target_cm - spawn_cm
    total = np.linalg.norm(seg)
    n = max(1, int(np.floor(total / step_cm)))
    pts = [spawn_cm + seg * (i * step_cm / total) for i in range(1, n + 1)]
    if np.linalg.norm(pts[-1] - target_cm) > 1e-6:
        pts.append(target_cm.copy())
    return pts


class PID:
    def __init__(self, kp, ki, kd, dt):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.i = np.zeros(3); self.prev = None
    def step(self, err):
        self.i += err * self.dt
        d = np.zeros(3) if self.prev is None else (err - self.prev) / self.dt
        self.prev = err.copy()
        return self.kp * err + self.ki * self.i + self.kd * d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d.xml"))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="run.mp4")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--hold", type=float, default=1.0,
                    help="seconds to linger on the final frame")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)
    pid = PID(KP, KI, KD, model.opt.timestep)

    # record every Nth physics step so playback ~ real time
    steps_per_frame = max(1, int(round(1.0 / (args.fps * model.opt.timestep))))

    mujoco.mj_resetData(model, data)
    spawn_cm, spawn_dist = random_spawn(rng)
    data.qpos[0:3] = spawn_cm * M
    data.qvel[0:3] = 0.0
    mujoco.mj_forward(model, data)

    wps = waypoints(spawn_cm, TARGET_CM)
    wi = 0
    inter_id = model.body("inter_target").mocapid[0]
    sx = model.joint("sphere_slide_x").qposadr[0]

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    # Look at the midpoint between a typical spawn region and the target so the
    # whole trajectory (which goes down to -5,-5,-5 cm, below the table) stays in view.
    cam.lookat[:] = TARGET_CM * M           # center on the target itself
    cam.distance = 0.34
    cam.azimuth = 135
    cam.elevation = -20

    frames = []
    hit = False
    for step in range(MAX_STEPS):
        pos_cm = data.qpos[sx:sx+3] / M
        if np.linalg.norm(pos_cm - TARGET_CM) <= TOUCH_CM:
            hit = True
            break
        if wi < len(wps) - 1 and np.linalg.norm(pos_cm - wps[wi]) < WP_REACH_CM:
            wi += 1
        goal_cm = wps[wi]
        data.mocap_pos[inter_id] = goal_cm * M
        err_m = (goal_cm - pos_cm) * M
        ctrl = np.clip(pid.step(err_m), -CTRL_CLIP, CTRL_CLIP)
        data.ctrl[0:3] = ctrl
        mujoco.mj_step(model, data)

        if step % steps_per_frame == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    # hold final frame
    renderer.update_scene(data, camera=cam)
    last = renderer.render()
    for _ in range(int(args.fps * args.hold)):
        frames.append(last)

    imageio.mimsave(args.out, frames, fps=args.fps, quality=8)

    print(f"Seed          : {args.seed}")
    print(f"Spawn distance: {spawn_dist:.2f} cm")
    print(f"Result        : {'HIT' if hit else 'MISS'} at step {step}")
    print(f"Frames        : {len(frames)}  ({args.width}x{args.height} @ {args.fps} fps)")
    print(f"Saved         : {args.out}")


if __name__ == "__main__":
    main()
