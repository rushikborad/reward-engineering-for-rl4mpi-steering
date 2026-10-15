# Experiment 11 - Hold test and weight sweeps

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this experiment, so that it can be read without opening the other files.

Three follow-up tests with PPO: (i) a hold-period test of already trained models, in which the episode continues after the first arrival to measure accuracy and smoothness while holding the target; (ii) a sweep of the control-penalty weight; (iii) a test with sensor noise in which the smoothness penalty can matter.

## Files
train_experiment11.py (weights, noise, suffix options), hold_eval.py (no training; needs a folder of trained models named `ppo_<reward>_seed<n>.zip` or `sac_<reward>_seed<n>.zip`), merge_experiment11.py, check_setup11.py and run files.
The environment this experiment runs in is in the `environment/` folder of this experiment (see below); the scripts find it by themselves, so they are run from this folder.

## Environment used here

The `environment/` folder holds the MuJoCo model and the environment module(s) this experiment runs in:

| File | What it is |
|---|---|
| `environment/easy_3d_focus_coils.xml` | MuJoCo scene (XML) of the environment |
| `environment/experiment2_env.py` | environment module (Python) |
| `environment/experiment8_env.py` | environment module (Python) |
| `environment/experiment9_env.py` | environment module (Python) |
| `environment/mpi3d_focus_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

## Protocol
Common protocol (unless stated): target (-2, -5, 10) cm; start distance 3-10 cm from the target; success radius 2 cm (precision 0.5 cm); 400-step episodes; 200,000 training steps; 5 seeds (0-4); 100 deterministic test episodes every 25,000 steps with evaluation seed 10000, so every run is tested from the same 100 start points. Deviations for this experiment are given in the description above and in the `*_config.json` files in `results/`.

## Run
```bash
cd part3_experiments/exp11_hold_test_and_weight_sweeps
python check_setup11.py
python train_experiment11.py --cases smooth --smooth-weight 0.1 --suffix _w0.1 --obs-noise-mm 3
python hold_eval.py --models-root <folder-with-trained-models>
```
Training output (models, TensorBoard logs, checkpoints, per-run CSVs) is written next to the script into `experimentN_results/`, `experimentN_models/`, `experimentN_tb/` and `experimentN_ckpt/`. These folders are git-ignored.

## Results
`results/` holds `experiment11_summary.csv`, `hold_summary_main.csv` and `hold_summary_experiment12.csv`.
