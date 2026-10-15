"""
3D PID reaching experiment for the 'easy' MuJoCo microrobot scene.

Design (all distances in cm; scene is in meters, so cm/100 = m):
  1. Random spawn is placed 7-14 cm from the fixed target.
  2. Target / spawn / intermediate markers are small (see XML sizes).
  3. Intermediate targets are generated every 2 cm along the straight path.
  4. Target is fixed at (-5, -5, -5) cm.
  5. Full 3D, including the -Z axis (target and spawn may have z < 0).
  6. Success = spawn sphere surface touches target diameter:
         center_distance <= r_sphere + r_target.

Run:  py pid_experiment.py --episodes 500 --seed 0 --csv results/results.csv
"""
import argparse
import csv
import numpy as np
import mujoco

M = 0.01  # 1 cm in meters

# ---- geometry (must match the XML) ----
TARGET_CM      = np.array([-5.0, -5.0, -5.0])
R_SPHERE_CM    = 0.6    # sphere_geom size in XML = 0.006 m
R_TARGET_CM    = 0.5    # target_geom size in XML = 0.005 m
TOUCH_CM       = R_SPHERE_CM + R_TARGET_CM   # success threshold (center distance)

DIST_MIN_CM    = 7.0
DIST_MAX_CM    = 14.0
WAYPOINT_STEP  = 2.0    # intermediate target every 2 cm

# ---- PID gains (per-axis, identical) ----
KP, KI, KD = 40.0, 2.0, 8.0
CTRL_CLIP  = 1.0        # matches motor ctrlrange
MAX_STEPS  = 8000       # sim steps per episode safety cap (raised from 4000)
WP_REACH_CM = 1.0       # advance to next waypoint when within 1 cm


def random_spawn(rng):
    """Uniform-ish direction, distance in [7,14] cm from the target."""
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    d = rng.uniform(DIST_MIN_CM, DIST_MAX_CM)
    return TARGET_CM + v * d, d


def waypoints(spawn_cm, target_cm, step_cm=WAYPOINT_STEP):
    """Intermediate targets every `step_cm` along the straight path."""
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
        self.i = np.zeros(3)
        self.prev = None

    def reset(self):
        self.i = np.zeros(3)
        self.prev = None

    def step(self, err):
        self.i += err * self.dt
        d = np.zeros(3) if self.prev is None else (err - self.prev) / self.dt
        self.prev = err.copy()
        return self.kp * err + self.ki * self.i + self.kd * d


def run_episode(model, data, rng, pid):
    mujoco.mj_resetData(model, data)
    pid.reset()

    spawn_cm, spawn_dist = random_spawn(rng)
    data.qpos[0:3] = spawn_cm * M
    data.qvel[0:3] = 0.0
    mujoco.mj_forward(model, data)

    wps = waypoints(spawn_cm, TARGET_CM)
    wi = 0
    inter_id = model.body("inter_target").mocapid[0]
    sx = model.joint("sphere_slide_x").qposadr[0]

    for step in range(MAX_STEPS):
        pos_cm = data.qpos[sx:sx+3] / M
        final_dist = np.linalg.norm(pos_cm - TARGET_CM)
        if final_dist <= TOUCH_CM:
            return True, spawn_dist, step, final_dist

        if wi < len(wps) - 1 and np.linalg.norm(pos_cm - wps[wi]) < WP_REACH_CM:
            wi += 1
        goal_cm = wps[wi]
        data.mocap_pos[inter_id] = goal_cm * M

        err_m = (goal_cm - pos_cm) * M
        ctrl = np.clip(pid.step(err_m), -CTRL_CLIP, CTRL_CLIP)
        data.ctrl[0:3] = ctrl
        mujoco.mj_step(model, data)

    pos_cm = data.qpos[sx:sx+3] / M
    final_dist = np.linalg.norm(pos_cm - TARGET_CM)
    return final_dist <= TOUCH_CM, spawn_dist, MAX_STEPS, final_dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d.xml"))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default="results.csv")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)
    pid = PID(KP, KI, KD, model.opt.timestep)

    rows = []
    successes = 0
    for ep in range(args.episodes):
        hit, dist, steps, final = run_episode(model, data, rng, pid)
        successes += int(hit)
        rows.append((ep, round(dist, 3), int(hit), steps, round(final, 3)))

    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "spawn_dist_cm", "success", "steps", "final_dist_cm"])
        w.writerows(rows)

    rate = successes / args.episodes
    print(f"Episodes         : {args.episodes}")
    print(f"Spawn distance   : {DIST_MIN_CM}-{DIST_MAX_CM} cm from target")
    print(f"Waypoint spacing : {WAYPOINT_STEP} cm")
    print(f"Target           : {tuple(TARGET_CM)} cm")
    print(f"Touch threshold  : {TOUCH_CM:.2f} cm (r_sphere+r_target)")
    print(f"MAX_STEPS        : {MAX_STEPS}")
    print(f"Successes        : {successes}")
    print(f"Success rate     : {rate*100:.1f} %")
    print(f"CSV written      : {args.csv}")

    bands = [(7, 9), (9, 11), (11, 12.5), (12.5, 14.001)]
    print("\nSuccess rate by spawn distance:")
    for lo, hi in bands:
        sub = [r for r in rows if lo <= r[1] < hi]
        if sub:
            s = sum(r[2] for r in sub)
            print(f"  {lo:>4}-{hi:<5} cm : {s:>3}/{len(sub):<3}  {100*s/len(sub):5.1f} %")


if __name__ == "__main__":
    main()