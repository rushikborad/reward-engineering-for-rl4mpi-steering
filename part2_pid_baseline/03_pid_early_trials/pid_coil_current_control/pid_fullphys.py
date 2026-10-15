import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse
import numpy as np
import fullphys as FP


class PID3D:
    def __init__(self, kp=60.0, ki=12.0, kd=8.0, u_scale=0.12, dt=1.0,
                 i_clamp=0.05, brake=8.0, brake_gate=0.03):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.u_scale = u_scale
        self.dt = dt
        self.i_clamp = i_clamp
        self.brake = brake
        self.brake_gate = brake_gate
        self.reset()

    def reset(self):
        self.integ = np.zeros(3)
        self.prev_e = None

    def __call__(self, err, vel, dist):
        self.integ += err * self.dt
        self.integ = np.clip(self.integ, -self.i_clamp, self.i_clamp)
        de = np.zeros(3) if self.prev_e is None else (err - self.prev_e) / self.dt
        self.prev_e = err.copy()
        u = self.kp * err + self.ki * self.integ + self.kd * de
        if dist < self.brake_gate:
            u = u - self.brake * vel
        a = np.clip(u * self.u_scale, -1.0, 1.0)
        return a.astype(np.float32)


def run_episode(env, pid, spawn=None, max_steps=400):
    obs, _ = env.reset()
    pid.reset()
    tgt = env._target_xyz.copy()
    md = np.inf
    for _ in range(max_steps):
        ball, vel = env._get_ball_state()
        err = tgt - ball
        dist = float(np.linalg.norm(err))
        md = min(md, dist)
        a = pid(err, vel, dist)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    final = float(np.linalg.norm(tgt - env._get_ball_state()[0]))
    return md, final


def evaluate(kp, ki, kd, u_scale, episodes, max_steps, seed=123,
             brake=4.0, verbose=True):
    env = FP.MPIScannerEnvDist(mode="xyz", max_steps=max_steps)
    dt = 1.0
    pid = PID3D(kp, ki, kd, u_scale, dt, brake=brake)
    mins, finals = [], []
    for ep in range(episodes):
        md, final = run_episode(env, pid, max_steps=max_steps)
        mins.append(md); finals.append(final)
        if verbose and ep < 8:
            print(f"  ep{ep+1}: closest={md*100:.2f} cm  final={final*100:.2f} cm")
    mins = np.array(mins)
    res = {
        "succ@3cm": float(np.mean(mins < 0.03) * 100),
        "prec@1cm": float(np.mean(mins < 0.01) * 100),
        "mean_closest_cm": float(np.mean(mins) * 100),
        "median_closest_cm": float(np.median(mins) * 100),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--maxsteps", type=int, default=400)
    ap.add_argument("--kp", type=float, default=60.0)
    ap.add_argument("--ki", type=float, default=12.0)
    ap.add_argument("--kd", type=float, default=8.0)
    ap.add_argument("--uscale", type=float, default=0.12)
    ap.add_argument("--brake", type=float, default=8.0)
    ap.add_argument("--grid", action="store_true", help="grid-search gains")
    args = ap.parse_args()

    if args.grid:
        print("Grid search (full-physics PID):")
        best = None
        grid = [
            (30, 5, 4, 0.06), (45, 8, 6, 0.06), (60, 10, 8, 0.06),
            (45, 8, 6, 0.10), (45, 8, 6, 0.04), (80, 15, 10, 0.06),
        ]
        for kp, ki, kd, us in grid:
            res = evaluate(kp, ki, kd, us, args.episodes, args.maxsteps,
                           brake=args.brake, verbose=False)
            print(f"  kp={kp:>3} ki={ki:>2} kd={kd:>2} uscale={us:.2f}  "
                  f"-> succ@3cm={res['succ@3cm']:.0f}%  mean={res['mean_closest_cm']:.2f}cm")
            if best is None or res["succ@3cm"] > best[1]["succ@3cm"]:
                best = ((kp, ki, kd, us), res)
        print(f"\nBEST: gains={best[0]}  succ@3cm={best[1]['succ@3cm']:.0f}%  "
              f"mean={best[1]['mean_closest_cm']:.2f}cm")
        return

    print(f"Full-physics PID:  kp={args.kp} ki={args.ki} kd={args.kd} "
          f"uscale={args.uscale} brake={args.brake}")
    res = evaluate(args.kp, args.ki, args.kd, args.uscale,
                   args.episodes, args.maxsteps, brake=args.brake)
    print("\n===== PID in full-physics environment "
          f"({args.episodes} episodes, target={FP.TARGET_OVERRIDE}) =====")
    print(f"SUCCESS @ 3 cm    = {res['succ@3cm']:.1f}%")
    print(f"PRECISION @ 1 cm  = {res['prec@1cm']:.1f}%")
    print(f"mean closest      = {res['mean_closest_cm']:.2f} cm")
    print(f"median closest    = {res['median_closest_cm']:.2f} cm")


if __name__ == "__main__":
    main()
