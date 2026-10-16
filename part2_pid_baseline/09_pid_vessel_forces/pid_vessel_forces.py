import argparse
import importlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "environment_fixed"))
from pid_eval_common import PID3D, run_episode, summarise, write_csv


def load_env(folder):
    for name in ("mpi3d_focus_env", "force_env"):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(HERE / folder))
    base = importlib.import_module("mpi3d_focus_env")
    force = importlib.import_module("force_env")
    sys.path.pop(0)
    return base, force.ForceMPI3DEnv


def profiles(a):
    zero = dict(blood_velocity_m_s=(0, 0, 0), pressure_gradient_pa_m=(0, 0, 0), effective_gravity_m_s2=0.0,
                roughness_mu=0.0, roughness_normal_force_n=a.roughness_normal_force_n)
    return {
        "clean": zero,
        "gravity": {**zero, "effective_gravity_m_s2": a.gravity_m_s2},
        "blood": {**zero, "blood_velocity_m_s": (a.blood_velocity_m_s, 0, 0),
                  "pressure_gradient_pa_m": (a.pressure_gradient_pa_m, 0, 0)},
        "roughness": {**zero, "roughness_mu": a.roughness_mu},
        "combined": dict(blood_velocity_m_s=(a.blood_velocity_m_s, 0, 0),
                         pressure_gradient_pa_m=(a.pressure_gradient_pa_m, 0, 0),
                         effective_gravity_m_s2=a.gravity_m_s2, roughness_mu=a.roughness_mu,
                         roughness_normal_force_n=a.roughness_normal_force_n),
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
    ap.add_argument("--blood-velocity-m-s", type=float, default=0.01)
    ap.add_argument("--pressure-gradient-pa-m", type=float, default=100.0)
    ap.add_argument("--gravity-m-s2", type=float, default=0.3)
    ap.add_argument("--roughness-mu", type=float, default=0.5)
    ap.add_argument("--roughness-normal-force-n", type=float, default=0.01)
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    a = ap.parse_args()
    thr = a.success_cm / 100.0
    summary = []
    for tag, folder in (("fixed", "environment_fixed"), ("original", "environment_original")):
        base, Env = load_env(folder)
        xml = str(HERE / folder / "easy_3d_focus_coils.xml")
        for name, prof in profiles(a).items():
            env = Env(xml=xml, target=np.asarray(a.target_cm) / 100.0, max_steps=a.max_steps,
                      success_thresh=thr, seed=a.eval_seed, **prof)
            env.set_spawn_range(a.spawn_min_cm / 100.0, a.spawn_max_cm / 100.0)
            pid = PID3D()
            rows = []
            for ep in range(a.episodes):
                r = run_episode(env, base, pid, a.eval_seed + ep, thr, a.max_steps)
                r.pop("hold")
                rows.append(dict(episode=ep + 1, profile=name, **r))
            env.close()
            write_csv(Path(a.results_dir) / f"pid_{tag}_{name}_episodes.csv", rows)
            s = summarise(rows, a.max_steps)
            summary.append(dict(environment=tag, profile=name, **s))
            print(f"{tag:8s} {name:9s}: success {100*s['success_rate']:.0f}%  OOB {100*s['oob_rate']:.0f}%  "
                  f"steps {s['mean_steps_successful']:.1f}  closest {s['mean_closest_mm']:.2f} mm", flush=True)
    write_csv(Path(a.results_dir) / "pid_vessel_forces_summary.csv", summary)


if __name__ == "__main__":
    main()
