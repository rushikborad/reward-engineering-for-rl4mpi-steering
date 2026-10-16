import argparse
import json
import sys
from pathlib import Path

import numpy as np
import optuna

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "environment"))
sys.path.insert(0, str(HERE.parent))
import mpi3d_focus_env as base
from experiment8_env import Experiment8Env
from pid_eval_common import PID3D, run_episode, summarise, write_csv


def evaluate(env, gains, seed0, episodes, thr, max_steps):
    pid = PID3D(kp=gains["kp"], ki=gains["ki"], kd=gains["kd"], brake=gains["brake"])
    rows = []
    for ep in range(episodes):
        r = run_episode(env, base, pid, seed0 + ep, thr, max_steps)
        r.pop("hold")
        rows.append(dict(episode=ep + 1, **r))
    return rows


def cost(rows, max_steps):
    return float(np.mean([r["steps"] if r["success"] else 2 * max_steps for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--search-seed", type=int, default=20000)
    ap.add_argument("--eval-seed", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--success-cm", type=float, default=2.0)
    ap.add_argument("--target-cm", nargs=3, type=float, default=[-2.0, -5.0, 10.0])
    ap.add_argument("--spawn-min-cm", type=float, default=3.0)
    ap.add_argument("--spawn-max-cm", type=float, default=10.0)
    ap.add_argument("--sampler-seed", type=int, default=0)
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    a = ap.parse_args()
    thr = a.success_cm / 100.0
    xml = str(HERE / "environment" / "easy_3d_focus_coils.xml")
    env = Experiment8Env(xml=xml, reward_type="dense", success_thresh=thr, target=np.asarray(a.target_cm) / 100.0,
                         max_steps=a.max_steps, seed=a.search_seed)
    env.set_spawn_range(a.spawn_min_cm / 100.0, a.spawn_max_cm / 100.0)

    def objective(trial):
        g = dict(kp=trial.suggest_float("kp", 0.2, 3.0), kd=trial.suggest_float("kd", 0.0, 2.0),
                 ki=trial.suggest_float("ki", 0.0, 0.5), brake=trial.suggest_float("brake", 0.0, 4.0))
        return cost(evaluate(env, g, a.search_seed, a.episodes, thr, a.max_steps), a.max_steps)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=a.sampler_seed))
    study.optimize(objective, n_trials=a.trials)
    tuned = {k: float(v) for k, v in study.best_params.items()}
    default = dict(kp=1.4, ki=0.0, kd=0.8, brake=2.0)
    out = []
    for label, g in (("hand-tuned", default), ("optuna", tuned)):
        env.reset(seed=a.eval_seed)
        rows = evaluate(env, g, a.eval_seed, 100, thr, a.max_steps)
        s = summarise(rows, a.max_steps)
        out.append(dict(setting=label, trials=a.trials if label == "optuna" else 0, **g, **s))
        print(f"{label:11s} kp={g['kp']:.3f} ki={g['ki']:.3f} kd={g['kd']:.3f} brake={g['brake']:.3f}: "
              f"success {100*s['success_rate']:.0f}%  steps {s['mean_steps_successful']:.1f}  "
              f"closest {s['mean_closest_mm']:.2f} mm", flush=True)
    env.close()
    res = Path(a.results_dir)
    write_csv(res / "pid_gain_search_summary.csv", out)
    write_csv(res / "pid_gain_search_trials.csv",
              [dict(trial=t.number, cost=t.value, **t.params) for t in study.trials])
    (res / "best_gains.json").write_text(json.dumps(tuned, indent=2))


if __name__ == "__main__":
    main()
