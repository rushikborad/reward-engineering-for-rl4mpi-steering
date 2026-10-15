"""
pid_book.py — classical PID baseline in the book-calibrated near-FFP environment.

The book env's action is the COMMANDED field-free-point position (normalised to the
reachable range about the field centre):
    action = (ffp_command - FIELD_CENTER) / REACH_MAX,   action in [-1,1]^3
A PID here computes a desired FFP from the position error and maps it to that action:
    e   = target - pos
    u   = Kp*e + Ki*integral(e) + Kd*d(e)/dt          (PID output = FFP offset)
    ffp_command = target + u          (command the FFP at/slightly past the target)
    action = clip((ffp_command - FIELD_CENTER)/REACH_MAX, -1, 1)

This is the fair PID analogue for the book env (its action is a commanded FFP, not
raw currents — see the full-physics env for a current-based PID).

Usage:
  py pid_book.py --episodes 100                 # evaluate PID over random episodes
  py pid_book.py --episodes 50 --kp 1.4 --kd 0.8
  py pid_book.py --grid --episodes 30           # grid-search gains
"""
import sys as _sys, pathlib as _pl  # env-path
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent / "environment"))
import argparse
import numpy as np
import mpi3d_book_env as E


class PID3D:
    def __init__(self, kp=1.4, ki=0.0, kd=0.8, dt=1.0, i_clamp=0.05, brake=2.0, brake_gate=0.02):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt; self.i_clamp = i_clamp
        self.brake = brake; self.brake_gate = brake_gate
        self.reset()
    def reset(self):
        self.integ = np.zeros(3); self.prev = None
    def __call__(self, err, vel, dist):
        self.integ += err * self.dt
        self.integ = np.clip(self.integ, -self.i_clamp, self.i_clamp)
        d = np.zeros(3) if self.prev is None else (err - self.prev)/self.dt
        self.prev = err.copy()
        u = self.kp*err + self.ki*self.integ + self.kd*d
        if dist < self.brake_gate:
            u = u - self.brake*vel
        return u


def run_episode(env, pid, max_steps):
    obs,_ = env.reset(); pid.reset()
    tgt = env._target.copy(); md = np.inf; success=False
    for _ in range(max_steps):
        pos = env._pos(); vel = env._vel()
        err = tgt - pos; dist = float(np.linalg.norm(err)); md = min(md, dist)
        if dist < 0.02:
            ffp_cmd = tgt
        else:
            u = pid(err, vel, dist)
            ffp_cmd = tgt + u
        action = np.clip((ffp_cmd - E.FIELD_CENTER)/E.REACH_MAX, -1, 1).astype(np.float32)
        obs, r, term, trunc, info = env.step(action)
        if info.get("success"): success=True
        if term or trunc: break
    return md, success


def evaluate(kp, ki, kd, brake, episodes, max_steps, success_cm, verbose=True):
    thr = success_cm/100.0
    env = E.MPI3DBookEnv(max_steps=max_steps, success_thresh=thr)
    pid = PID3D(kp, ki, kd, brake=brake)
    mins = []; succ=0
    for ep in range(episodes):
        md, ok = run_episode(env, pid, max_steps)
        mins.append(md); succ+=ok
        if verbose and ep < 8:
            print(f"  ep{ep+1}: closest={md*1000:.1f} mm  {'SUCCESS' if ok else 'miss'}")
    mins = np.array(mins)
    return {
        "succ@%gcm"%success_cm: float(100*succ/episodes),
        "mean_closest_mm": float(np.mean(mins)*1000),
        "median_closest_mm": float(np.median(mins)*1000),
        "prec@1cm": float(np.mean(mins < 0.01)*100),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--maxsteps", type=int, default=400)
    ap.add_argument("--kp", type=float, default=1.4)
    ap.add_argument("--ki", type=float, default=0.0)
    ap.add_argument("--kd", type=float, default=0.8)
    ap.add_argument("--brake", type=float, default=2.0)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()

    if args.grid:
        print("Grid search (PID in book env):")
        best = None
        for kp,ki,kd in [(1.0,0,0.4),(1.4,0,0.8),(2.0,0,1.0),(1.4,0.2,0.8),(3.0,0,1.5),(1.0,0.1,0.3)]:
            res = evaluate(kp,ki,kd,args.brake,args.episodes,args.maxsteps,args.success_cm,verbose=False)
            key = "succ@%gcm"%args.success_cm
            print(f"  kp={kp:>3} ki={ki:>3} kd={kd:>3} -> {key}={res[key]:.0f}%  mean={res['mean_closest_mm']:.1f}mm")
            if best is None or res[key] > best[1][key]:
                best = ((kp,ki,kd), res)
        print(f"\nBEST gains={best[0]}  {list(best[1].items())}")
        return

    print(f"PID in book env: kp={args.kp} ki={args.ki} kd={args.kd} brake={args.brake}")
    res = evaluate(args.kp,args.ki,args.kd,args.brake,args.episodes,args.maxsteps,args.success_cm)
    print(f"\n===== PID in book environment ({args.episodes} episodes) =====")
    for k,v in res.items():
        print(f"  {k:<18} = {v:.1f}" + ("%" if "succ" in k or "prec" in k else " mm"))


if __name__ == "__main__":
    main()