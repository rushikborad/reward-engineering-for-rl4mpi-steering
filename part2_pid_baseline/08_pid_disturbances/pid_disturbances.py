import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "environment"))
sys.path.insert(0, str(HERE.parent))
import mpi3d_focus_env as base
from experiment5_env import Experiment5Env
from pid_eval_common import PID3D, run_episode, summarise, write_csv

PROFILES = {
    "clean": dict(obs_noise_cm=0.0, action_noise_std=0.0, action_delay_steps=0, action_bias_std=0.0),
    "mild": dict(obs_noise_cm=0.10, action_noise_std=0.05, action_delay_steps=0, action_bias_std=0.02),
    "medium": dict(obs_noise_cm=0.20, action_noise_std=0.10, action_delay_steps=1, action_bias_std=0.05),
    "strong": dict(obs_noise_cm=0.40, action_noise_std=0.15, action_delay_steps=2, action_bias_std=0.08),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--eval-seed", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--target-cm", nargs=3, type=float, default=[-2.0, -3.0, 10.0])
    ap.add_argument("--spawn-min-cm", type=float, default=3.0)
    ap.add_argument("--spawn-max-cm", type=float, default=10.0)
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    a = ap.parse_args()
    thr = a.success_cm / 100.0
    xml = str(HERE / "environment" / "easy_3d_focus_coils.xml")
    summary = []
    for name, prof in PROFILES.items():
        env = Experiment5Env(xml=xml, target=np.asarray(a.target_cm) / 100.0, max_steps=a.max_steps,
                             success_thresh=thr, seed=a.eval_seed, **prof)
        env.set_spawn_range(a.spawn_min_cm / 100.0, a.spawn_max_cm / 100.0)
        pid = PID3D()
        rows = []
        for ep in range(a.episodes):
            r = run_episode(env, base, pid, a.eval_seed + ep, thr, a.max_steps, sensor_noise_cm=prof["obs_noise_cm"])
            r.pop("hold")
            rows.append(dict(episode=ep + 1, condition=name, **r))
        env.close()
        write_csv(Path(a.results_dir) / f"pid_{name}_episodes.csv", rows)
        s = summarise(rows, a.max_steps)
        summary.append(dict(condition=name, **prof, **s))
        print(f"{name:7s}: success {100*s['success_rate']:.0f}%  OOB {100*s['oob_rate']:.0f}%  "
              f"steps {s['mean_steps_successful']:.1f}  closest {s['mean_closest_mm']:.2f} mm", flush=True)
    write_csv(Path(a.results_dir) / "pid_disturbances_summary.csv", summary)


if __name__ == "__main__":
    main()
