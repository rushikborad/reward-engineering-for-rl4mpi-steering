# Experiment 5 - Sensor and actuator disturbances

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this experiment, so that it can be read without opening the other files.

SAC is trained either nominally (clean observations and commands) or robustly (randomised sensor noise, actuator noise, episode bias and delay). Both policies are evaluated from the same 100 starts under four conditions: clean, mild, medium and strong.

## Files
train_experiment5.py. Environment: `environment/experiment5_env.py`.
The environment this experiment runs in is in the `environment/` folder of this experiment (see below); the scripts find it by themselves, so they are run from this folder.

## Environment used here

The `environment/` folder holds the MuJoCo model and the environment module(s) this experiment runs in:

| File | What it is |
|---|---|
| `environment/easy_3d_focus_coils.xml` | MuJoCo scene (XML) of the environment |
| `environment/experiment5_env.py` | environment module (Python) |
| `environment/mpi3d_focus_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

## Protocol
Common protocol (unless stated): target (-2, -5, 10) cm; start distance 3-10 cm from the target; success radius 2 cm (precision 0.5 cm); 400-step episodes; 200,000 training steps; 5 seeds (0-4); 100 deterministic test episodes every 25,000 steps with evaluation seed 10000, so every run is tested from the same 100 start points. Deviations for this experiment are given in the description above and in the `*_config.json` files in `results/`.

## Run
```bash
cd part3_experiments/exp05_disturbance_robustness
python train_experiment5.py --modes nominal robust --steps 200000 --seeds 0 1 2 3 4
```
Training output (models, TensorBoard logs, checkpoints, per-run CSVs) is written next to the script into `experimentN_results/`, `experimentN_models/`, `experimentN_tb/` and `experimentN_ckpt/`. These folders are git-ignored.

## Results
`results/` holds the summary CSV and the configuration.

> **Note on `results/experiment5_summary.csv`:** this file comes from a short test run (10,000 training steps, 10 evaluation episodes, one seed). It is not the result of the full experiment.
