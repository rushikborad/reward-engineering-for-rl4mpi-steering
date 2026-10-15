"""
Record 10 PID reaching runs (spanning the four distance bands) into ONE MP4.

Bands and how many clips from each:
    7    - 9     cm : 3 runs
    9    - 11    cm : 3 runs
    11   - 12.5  cm : 2 runs
    12.5 - 14.001 cm: 2 runs
                      -------
                      10 runs total

Each clip spawns the robot at the chosen distance in a random 3D direction,
runs the PID controller to the target at (-5,-5,+5) cm, and is labelled with
its band, distance and hit/miss. Clips are concatenated back-to-back.

Run:
  py record_multi.py --out pid_10runs.mp4
  py record_multi.py --out pid_10runs.mp4 --seed 5 --fps 60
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
WAYPOINT_STEP = 2.0
KP, KI, KD = 40.0, 2.0, 8.0
CTRL_CLIP = 1.0
MAX_STEPS = 8000
WP_REACH_CM = 1.0
VIDEO_MAX_STEPS = 3500  # per-clip cap (curved paths are longer than straight)

# (low, high, n_runs, label) — 10 runs total
BANDS = [
    (7.0,  9.0,   3, "7-9 cm"),
    (9.0,  11.0,  3, "9-11 cm"),
    (11.0, 12.5,  2, "11-12.5 cm"),
    (12.5, 14.001,2, "12.5-14 cm"),
]


def spawn_at(rng, dist_cm):
    """Random 3D direction at a fixed distance from the target, biased toward
    open space (away from the nearby cage walls) so runs don't wedge."""
    for _ in range(50):
        v = rng.normal(size=3); v /= np.linalg.norm(v)
        cand = TARGET_CM + v * dist_cm
        # keep spawn comfortably inside the cage interior (cm):
        #   x,y in about [-16, 16], z in about [1, 20]
        if -16 < cand[0] < 16 and -16 < cand[1] < 16 and 1 < cand[2] < 20:
            return cand
    return TARGET_CM + v * dist_cm  # fallback


def _catmull_rom(P, samples=400):
    """Sample a Catmull-Rom spline through the given control points."""
    P = [np.asarray(p, float) for p in P]
    pts = []
    for i in range(len(P) - 3):
        p0, p1, p2, p3 = P[i], P[i+1], P[i+2], P[i+3]
        for t in np.linspace(0, 1, samples // (len(P) - 3), endpoint=False):
            t2, t3 = t*t, t*t*t
            pts.append(0.5 * ((2*p1) +
                              (-p0 + p2) * t +
                              (2*p0 - 5*p1 + 4*p2 - p3) * t2 +
                              (-p0 + 3*p1 - 3*p2 + p3) * t3))
    pts.append(P[-2])
    return np.array(pts)


def _resample_by_arclength(curve, step_cm):
    """Return points spaced ~step_cm apart along the curve (by arc length)."""
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    n = max(1, int(np.floor(total / step_cm)))
    targets = [i * step_cm for i in range(1, n + 1)]
    out = []
    for d in targets:
        j = np.searchsorted(s, d)
        j = min(max(j, 1), len(curve) - 1)
        f = (d - s[j-1]) / max(s[j] - s[j-1], 1e-9)
        out.append(curve[j-1] + f * (curve[j] - curve[j-1]))
    if np.linalg.norm(out[-1] - curve[-1]) > 1e-6:
        out.append(curve[-1])
    return out


def waypoints_spline(spawn_cm, target_cm, rng, step_cm=WAYPOINT_STEP):
    """Randomized curved path: 1-2 off-line control points bow the path into
    an arc or S-curve, sampled every `step_cm` along the arc length."""
    seg = target_cm - spawn_cm
    L = np.linalg.norm(seg)
    d = seg / max(L, 1e-9)
    # two independent unit vectors perpendicular to the segment
    perp = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(d, [0, 1.0, 0])
    perp /= np.linalg.norm(perp)
    perp2 = np.cross(d, perp); perp2 /= np.linalg.norm(perp2)

    bow = rng.uniform(0.25, 0.5) * L          # how far the curve bulges
    a1 = rng.uniform(0, 2*np.pi)              # random bulge direction 1
    off1 = (np.cos(a1)*perp + np.sin(a1)*perp2) * bow

    if rng.random() < 0.5:
        # single arc: one control point near the middle
        ctrl = [spawn_cm + d*L*0.5 + off1]
    else:
        # S-curve: two control points bulging opposite ways
        a2 = a1 + np.pi + rng.uniform(-0.6, 0.6)
        off2 = (np.cos(a2)*perp + np.sin(a2)*perp2) * bow * rng.uniform(0.6, 1.0)
        ctrl = [spawn_cm + d*L*0.33 + off1,
                spawn_cm + d*L*0.66 + off2]

    P = [spawn_cm, spawn_cm, *ctrl, target_cm, target_cm]  # padded ends
    curve = _catmull_rom(P)
    return _resample_by_arclength(curve, step_cm)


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
    def reset(self):
        self.i = np.zeros(3); self.prev = None
    def step(self, err):
        self.i += err * self.dt
        d = np.zeros(3) if self.prev is None else (err - self.prev) / self.dt
        self.prev = err.copy()
        return self.kp * err + self.ki * self.i + self.kd * d


# ---- tiny 5x7 bitmap font for burning labels into frames (no extra deps) ----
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
 ':':["00000","01100","01100","00000","01100","01100","00000"],
 ' ':["00000","00000","00000","00000","00000","00000","00000"],
 'c':["00000","00000","01110","10000","10000","10001","01110"],
 'm':["00000","00000","11011","10101","10101","10101","10101"],
 'R':["11110","10001","10001","11110","10100","10010","10001"],
 'U':["10001","10001","10001","10001","10001","10001","01110"],
 'N':["10001","11001","10101","10011","10001","10001","10001"],
 'H':["10001","10001","10001","11111","10001","10001","10001"],
 'I':["01110","00100","00100","00100","00100","00100","01110"],
 'T':["11111","00100","00100","00100","00100","00100","00100"],
 'M':["10001","11011","10101","10001","10001","10001","10001"],
 'S':["01110","10001","10000","01110","00001","10001","01110"],
 '/':["00001","00010","00010","00100","01000","01000","10000"],
 '#':["01010","01010","11111","01010","11111","01010","01010"],
}

def draw_text(img, text, x, y, scale=3, color=(255,255,255)):
    for ch in text:
        glyph = FONT.get(ch, FONT[' '])
        for r, row in enumerate(glyph):
            for c, bit in enumerate(row):
                if bit == '1':
                    y0 = y + r*scale; x0 = x + c*scale
                    img[y0:y0+scale, x0:x0+scale] = color
        x += (5*scale + scale)


def run_clip(model, data, pid, spawn_cm, band_label, dist_cm, fps, timestep,
             renderer, cam, run_idx, n_total, rng):
    mujoco.mj_resetData(model, data)
    pid.reset()
    data.qpos[0:3] = spawn_cm * M
    data.qvel[0:3] = 0.0
    mujoco.mj_forward(model, data)

    wps = waypoints_spline(spawn_cm, TARGET_CM, rng)   # curved, randomized path
    wi = 0
    inter_id = model.body("inter_target").mocapid[0]
    sx = model.joint("sphere_slide_x").qposadr[0]
    steps_per_frame = max(1, int(round(1.0 / (fps * timestep))))

    frames = []
    hit = False
    step = 0
    for step in range(VIDEO_MAX_STEPS):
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
            frames.append(renderer.render().copy())

    renderer.update_scene(data, camera=cam)
    last = renderer.render().copy()
    for _ in range(int(fps * 0.8)):
        frames.append(last.copy())

    # burn labels on every frame
    result = "HIT" if hit else "MISS"
    line1 = f"RUN {run_idx}/{n_total}  {band_label}"
    line2 = f"DIST {dist_cm:.2f} cm   {result}"
    col = (90, 255, 90) if hit else (255, 120, 120)
    for fr in frames:
        draw_text(fr, line1, 20, 20, scale=3, color=(255,255,255))
        draw_text(fr, line2, 20, 55, scale=3, color=col)
    return frames, hit, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d.xml"))
    ap.add_argument("--out", default="pid_10runs.mp4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=60)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)
    pid = PID(KP, KI, KD, model.opt.timestep)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = TARGET_CM * M
    cam.distance = 0.34
    cam.azimuth = 135
    cam.elevation = -20

    # build the list of (distance, band_label) — 10 runs
    plan = []
    for lo, hi, n, label in BANDS:
        for _ in range(n):
            plan.append((rng.uniform(lo, hi), label))

    all_frames = []
    print(f"Rendering {len(plan)} runs into {args.out}\n")
    hits = 0
    for i, (dist, label) in enumerate(plan, 1):
        spawn = spawn_at(rng, dist)
        frames, hit, step = run_clip(model, data, pid, spawn, label, dist,
                                     args.fps, model.opt.timestep,
                                     renderer, cam, i, len(plan), rng)
        hits += int(hit)
        all_frames.extend(frames)
        print(f"  run {i:2d}  {label:<11}  dist {dist:5.2f} cm  "
              f"{'HIT ' if hit else 'MISS'}  steps {step:4d}  frames {len(frames)}")

    imageio.mimsave(args.out, all_frames, fps=args.fps, quality=8)
    print(f"\nTotal runs   : {len(plan)}")
    print(f"Hits         : {hits}/{len(plan)}")
    print(f"Total frames : {len(all_frames)}  (~{len(all_frames)/args.fps:.1f} s)")
    print(f"Saved        : {args.out}")


if __name__ == "__main__":
    main()