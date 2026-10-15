# Experiment 8 - Seven rewards in 3D (Batches A/B, Exp 12)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this experiment, so that it can be read without opening the other files.

All seven reward designs (sparse, dense, PBRS, waypoint, shell, well, rings) in the 3D environment of Experiments 1-3, with PPO and SAC. The PID baseline in the same environment and with the same 100 start points is in [`../../part2_pid_baseline/04_pid_final_environment_3d`](../../part2_pid_baseline/04_pid_final_environment_3d). The folder also contains the later batches: Batch A (PPO, 3D, seven rewards, 200k steps), Batch B (SAC, reachable target, seven rewards, 100k steps) and Experiment 12 (PPO, reachable target (-2, -3, 10) cm, seven rewards in four groups, 100k steps).

## Files
train_experiment8.py (CPU), train_experiment8_gpu.py, merge_experiment8.py, summarize_experiment8.py, check_setup.py, and Windows run files (`run_100k_parallel_4windows.bat`, `run_100k_sequential.bat`, `run_pending_gpu.ps1`). Environment: `environment/experiment8_env.py`.
The environment this experiment runs in is in the `environment/` folder of this experiment (see below); the scripts find it by themselves, so they are run from this folder.

## Environment used here

The `environment/` folder holds the MuJoCo model and the environment module(s) this experiment runs in:

| File | What it is |
|---|---|
| `environment/easy_3d_focus_coils.xml` | MuJoCo scene (XML) of the environment |
| `environment/experiment8_env.py` | environment module (Python) |
| `environment/mpi3d_focus_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

## Protocol
Common protocol (unless stated): target (-2, -5, 10) cm; start distance 3-10 cm from the target; success radius 2 cm (precision 0.5 cm); 400-step episodes; 200,000 training steps; 5 seeds (0-4); 100 deterministic test episodes every 25,000 steps with evaluation seed 10000, so every run is tested from the same 100 start points. Deviations for this experiment are given in the description above and in the `*_config.json` files in `results/`.

## Run
```bash
cd part3_experiments/exp08_seven_rewards_3d
python check_setup.py
python train_experiment8.py --algorithms ppo --rewards waypoint shell well rings --seeds 0 1 2 3 4 --steps 200000 --eval-episodes 100
python merge_experiment8.py
```
Training output (models, TensorBoard logs, checkpoints, per-run CSVs) is written next to the script into `experimentN_results/`, `experimentN_models/`, `experimentN_tb/` and `experimentN_ckpt/`. These folders are git-ignored.

## Results
`results/` holds `main_summary.csv`, the Batch A / Batch B summaries and the four Experiment 12 group summaries, with their configuration files.
