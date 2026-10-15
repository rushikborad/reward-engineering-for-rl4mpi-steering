# Experiment 9 - Seven rewards in 2D

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this experiment, so that it can be read without opening the other files.

The 3D focus-coil model restricted to the horizontal plane through the target (same dynamics, target, start distance and reward code), with all seven rewards. The PID baseline in this environment is in [`../../part2_pid_baseline/05_pid_final_environment_2d`](../../part2_pid_baseline/05_pid_final_environment_2d).

## Files
train_experiment9.py, merge_experiment9.py, summarize_experiment9.py, check_setup9.py and run files for the PPO and SAC plans. Environment: `environment/experiment9_env.py`.
The environment this experiment runs in is in the `environment/` folder of this experiment (see below); the scripts find it by themselves, so they are run from this folder.

## Environment used here

The `environment/` folder holds the MuJoCo model and the environment module(s) this experiment runs in:

| File | What it is |
|---|---|
| `environment/easy_3d_focus_coils.xml` | MuJoCo scene (XML) of the environment |
| `environment/experiment8_env.py` | environment module (Python) |
| `environment/experiment9_env.py` | environment module (Python) |
| `environment/mpi3d_focus_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

## Protocol
Common protocol (unless stated): target (-2, -5, 10) cm; start distance 3-10 cm from the target; success radius 2 cm (precision 0.5 cm); 400-step episodes; 200,000 training steps; 5 seeds (0-4); 100 deterministic test episodes every 25,000 steps with evaluation seed 10000, so every run is tested from the same 100 start points. Deviations for this experiment are given in the description above and in the `*_config.json` files in `results/`.

## Run
```bash
cd part3_experiments/exp09_seven_rewards_2d
python check_setup9.py
python train_experiment9.py --algorithms ppo --seeds 0 1 2 3 4 --steps 200000 --eval-episodes 100
```
Training output (models, TensorBoard logs, checkpoints, per-run CSVs) is written next to the script into `experimentN_results/`, `experimentN_models/`, `experimentN_tb/` and `experimentN_ckpt/`. These folders are git-ignored.

## Results
`results/` holds the summary CSV.
