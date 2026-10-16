import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "environment"))
sys.path.insert(0, str(HERE.parent))
import mpi3d_focus_env as base
from experiment8_env import Experiment8Env
from experiment9_env import Experiment9Env
from pid_eval_common import PID3D, run_episode, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--hold-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--eval-seed", type=int, default=10000)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--target-cm", nargs=3, type=float, default=[-2.0, -5.0, 10.0])
    ap.add_argument("--spawn-min-cm", type=float, default=3.0)
    ap.add_argument("--spawn-max-cm", type=float, default=10.0)
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    a = ap.parse_args()
    thr = a.success_cm / 100.0
    xml = str(HERE / "environment" / "easy_3d_focus_coils.xml")
    out = []
    for dim, cls in (("3D", Experiment8Env), ("2D", Experiment9Env)):
        env = cls(xml=xml, reward_type="dense", success_thresh=thr, target=np.asarray(a.target_cm) / 100.0,
                  max_steps=10 ** 6, seed=a.eval_seed)
        env.set_spawn_range(a.spawn_min_cm / 100.0, a.spawn_max_cm / 100.0)
        pid = PID3D()
        rows = [run_episode(env, base, pid, a.eval_seed + ep, thr, a.max_steps, hold_steps=a.hold_steps)
                for ep in range(a.episodes)]
        env.close()
        full = [r for r in rows if r["reached"] and len(r["hold"]) >= a.hold_steps]
        allhold = np.concatenate([r["hold"] for r in rows if len(r["hold"])])
        last = np.concatenate([r["hold"][-50:] for r in rows if len(r["hold"]) >= 50])
        out.append(dict(dim=dim, controller="pid", episodes=a.episodes,
                        reach_rate=float(np.mean([r["reached"] for r in rows])),
                        oob_rate=float(np.mean([r["out_of_bounds"] for r in rows])),
                        completed_hold_rate=len(full) / a.episodes,
                        hold_mean_mm=float(allhold.mean() * 1000), hold_last50_mm=float(last.mean() * 1000),
                        hold_within_2cm=float(np.mean(allhold < 0.02)), hold_within_1cm=float(np.mean(allhold < 0.01)),
                        hold_within_0p5cm=float(np.mean(allhold < 0.005)),
                        hold_delta_action=float(np.mean([r["mean_delta_action"] for r in rows]))))
        print(f"{dim}: reach {100*out[-1]['reach_rate']:.0f}%  hold mean {out[-1]['hold_mean_mm']:.2f} mm  "
              f"last50 {out[-1]['hold_last50_mm']:.2f} mm  within 1 cm {100*out[-1]['hold_within_1cm']:.1f}%  "
              f"delta action {out[-1]['hold_delta_action']:.3f}", flush=True)
    write_csv(Path(a.results_dir) / "pid_hold_summary.csv", out)


if __name__ == "__main__":
    main()
