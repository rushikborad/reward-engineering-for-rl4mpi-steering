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
from pid_eval_common import PID3D, run_episode, summarise, write_csv

TARGETS = {"main": (-2.0, -5.0, 10.0), "reachable": (-2.0, -3.0, 10.0), "edge": (-5.0, -3.0, 10.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--eval-seed", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--spawn-min-cm", type=float, default=3.0)
    ap.add_argument("--spawn-max-cm", type=float, default=10.0)
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    a = ap.parse_args()
    thr = a.success_cm / 100.0
    xml = str(HERE / "environment" / "easy_3d_focus_coils.xml")
    summary = []
    for dim, cls in (("3D", Experiment8Env), ("2D", Experiment9Env)):
        for name, tgt in TARGETS.items():
            env = cls(xml=xml, reward_type="dense", success_thresh=thr, target=np.asarray(tgt) / 100.0,
                      max_steps=a.max_steps, seed=a.eval_seed)
            env.set_spawn_range(a.spawn_min_cm / 100.0, a.spawn_max_cm / 100.0)
            pid = PID3D()
            rows = []
            for ep in range(a.episodes):
                r = run_episode(env, base, pid, a.eval_seed + ep, thr, a.max_steps)
                r.pop("hold")
                rows.append(dict(episode=ep + 1, **r))
            env.close()
            write_csv(Path(a.results_dir) / f"pid_{dim}_{name}_episodes.csv", rows)
            s = summarise(rows, a.max_steps)
            summary.append(dict(dim=dim, target=name, target_x_cm=tgt[0], target_y_cm=tgt[1], target_z_cm=tgt[2], **s))
            print(f"{dim} {name:9s}: success {100*s['success_rate']:.0f}%  OOB {100*s['oob_rate']:.0f}%  "
                  f"steps {s['mean_steps_successful']:.1f}  closest {s['mean_closest_mm']:.2f} mm", flush=True)
    write_csv(Path(a.results_dir) / "pid_targets_summary.csv", summary)


if __name__ == "__main__":
    main()
