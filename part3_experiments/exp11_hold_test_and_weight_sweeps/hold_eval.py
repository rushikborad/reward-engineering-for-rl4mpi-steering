"""Hold-period test of ALREADY TRAINED models (no training): how accurately and how smoothly does each reward hold the target?

The normal evaluation stops the episode the moment the robot first comes within 2 cm, so every reward looks the same (about 19.7 mm).
Here the episode keeps running for --hold-steps more steps after the first arrival, and we measure the steady behaviour.

    py hold_eval.py --models-root "<folder-with-trained-models>"

It searches the folder (and sub-folders) for final models named  ppo_<reward>_seed<n>.zip  or  sac_<reward>_seed<n>.zip
(<reward> = sparse, dense, pbrs, waypoint, shell, well, rings), decides 2D or 3D from the model's action size, and writes
experiment11_hold_results/hold_summary.csv (one row per model).
"""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import argparse, csv, math, os, re, sys, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path
import numpy as np

REWARDS = ("sparse", "dense", "pbrs", "waypoint", "shell", "well", "rings")
PAT = re.compile(r"^(ppo|sac)_(%s)_seed(\d+)\.zip$" % "|".join(REWARDS))


def find_models(root):
    found, seen = [], {}
    for dirpath, _dirs, files in os.walk(root):
        for f in sorted(files):
            m = PAT.match(f)
            if m:
                found.append((m.group(1), m.group(2), int(m.group(3)), os.path.join(dirpath, f)))
    return found


def make_env(dim3, args):
    from experiment8_env import Experiment8Env
    from experiment9_env import Experiment9Env
    cls = Experiment8Env if dim3 else Experiment9Env
    env = cls(xml=args.xml, reward_type="dense", success_thresh=args.success_cm / 100.0,
              target=np.asarray(args.target_cm) / 100.0, max_steps=10 ** 6, seed=args.eval_seed)
    env.set_spawn_range(args.spawn_min_cm / 100.0, args.spawn_max_cm / 100.0)
    return env


def run_model(algo, path, args):
    from stable_baselines3 import PPO, SAC
    model = (PPO if algo == "ppo" else SAC).load(path, device="cpu")
    dim3 = int(model.action_space.shape[0]) == 3
    env = make_env(dim3, args)
    thr = args.success_cm / 100.0
    rows = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.eval_seed + ep)
        reached, oob, prev, hold_d, hold_da = False, False, None, [], []
        for t in range(args.max_steps + args.hold_steps):
            act, _ = model.predict(obs, deterministic=True)
            obs, _r, _te, _tr, info = env.step(act)      # termination on success is deliberately ignored
            d = float(info["dist"])
            if not reached and d < thr:
                reached = True
            if reached:
                hold_d.append(d)
                if prev is not None:
                    hold_da.append(float(np.linalg.norm(np.asarray(act) - prev)))
                prev = np.asarray(act, dtype=float).copy()
                if len(hold_d) >= args.hold_steps:
                    break
            if info["oob"]:
                oob = True
                break
            if not reached and t >= args.max_steps - 1:
                break
        rows.append(dict(reached=reached, oob=oob, n=len(hold_d), d=np.asarray(hold_d), da=np.asarray(hold_da)))
    env.close()
    full = [r for r in rows if r["reached"] and r["n"] >= args.hold_steps]
    allhold = np.concatenate([r["d"] for r in rows if r["n"] > 0]) if any(r["n"] > 0 for r in rows) else np.array([np.nan])
    last = np.concatenate([r["d"][-50:] for r in rows if r["n"] >= 50]) if any(r["n"] >= 50 for r in rows) else np.array([np.nan])
    dA = np.concatenate([r["da"] for r in rows if len(r["da"])]) if any(len(r["da"]) for r in rows) else np.array([np.nan])
    return dict(dim="3D" if dim3 else "2D", algorithm=algo, episodes=args.episodes,
                reach_rate=float(np.mean([r["reached"] for r in rows])), oob_rate=float(np.mean([r["oob"] for r in rows])),
                completed_hold_rate=float(len(full) / args.episodes),
                hold_mean_mm=float(np.nanmean(allhold) * 1000), hold_last50_mm=float(np.nanmean(last) * 1000),
                hold_within_2cm=float(np.mean(allhold < 0.02)), hold_within_1cm=float(np.mean(allhold < 0.01)),
                hold_within_0p5cm=float(np.mean(allhold < 0.005)), hold_delta_action=float(np.nanmean(dA)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", default=".")
    ap.add_argument("--out", default="experiment11_hold_results")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--hold-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--eval-seed", type=int, default=10000)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--target-cm", nargs=3, type=float, default=[-2.0, -5.0, 10.0])
    ap.add_argument("--spawn-min-cm", type=float, default=3.0)
    ap.add_argument("--spawn-max-cm", type=float, default=10.0)
    ap.add_argument("--xml", default=str(_ENV / str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d_focus_coils.xml")))
    ap.add_argument("--only", default="", help="optional text filter on the file path, e.g. experiment9")
    args = ap.parse_args()
    models = find_models(args.models_root)
    if args.only:
        models = [m for m in models if args.only.lower() in m[3].lower()]
    print(f"found {len(models)} model files under {args.models_root}", flush=True)
    if not models:
        sys.exit("No models found. Expected files like ppo_dense_seed0.zip in a models folder.")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for algo, reward, seed, path in models:
        try:
            r = run_model(algo, path, args)
        except Exception as e:                                   # keep going if one file is unusable
            print(f"SKIPPED {path}: {e}", flush=True); continue
        key = (r["dim"], algo, reward, seed)
        if key in seen:
            print(f"duplicate {key} (ignored): {path}", flush=True); continue
        seen.add(key)
        r.update(reward=reward, seed=seed, model_path=path); rows.append(r)
        print(f"{r['dim']} {algo} {reward:8s} seed{seed}: reach {100*r['reach_rate']:.0f}% | hold mean {r['hold_mean_mm']:.1f} mm | within 1 cm {100*r['hold_within_1cm']:.0f}% | oob {100*r['oob_rate']:.0f}%", flush=True)
        with (out / "hold_summary.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"done: {len(rows)} models -> {out}/hold_summary.csv", flush=True)


if __name__ == "__main__":
    main()
