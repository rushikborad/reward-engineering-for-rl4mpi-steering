# Experiment 0 - Focus-coil prototype

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this experiment, so that it can be read without opening the other files.

First working training and rendering scripts for the visible, book-based focus-field MuJoCo scene. It was used to check that the focus coils extend the reachable range (about 5 cm drive-only to about 15 cm) before the controlled experiments were designed.

## Files
train_focus_sac.py (SAC/PPO training with optional spawn-distance curriculum and automatic MP4), render_focus_sac.py (rendering of trained policies). The PID rendering script of this experiment, `render_pid_focus.py`, and its simulation video are stored in Part II, in `part2_pid_baseline/03_pid_early_trials/pid_focus_coil_experiment0/`, because every PID file lives there.
The environment this experiment runs in is in the `environment/` folder of this experiment (see below); the scripts find it by themselves, so they are run from this folder.

## Environment used here

The `environment/` folder holds the MuJoCo model and the environment module(s) this experiment runs in:

| File | What it is |
|---|---|
| `environment/easy_3d_focus_coils.xml` | MuJoCo scene (XML) of the environment |
| `environment/mpi3d_focus_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

## Protocol
Common protocol (unless stated): target (-2, -5, 10) cm; start distance 3-10 cm from the target; success radius 2 cm (precision 0.5 cm); 400-step episodes; 200,000 training steps; 5 seeds (0-4); 100 deterministic test episodes every 25,000 steps with evaluation seed 10000, so every run is tested from the same 100 start points. Deviations for this experiment are given in the description above and in the `*_config.json` files in `results/`.

## Run
```bash
cd part3_experiments/exp00_prototype
python train_focus_sac.py --algo sac --steps 200000 --curriculum
python render_focus_sac.py --help
```
Training output (models, TensorBoard logs, checkpoints, per-run CSVs) is written next to the script into `experimentN_results/`, `experimentN_models/`, `experimentN_tb/` and `experimentN_ckpt/`. These folders are git-ignored.

## Results
Short demonstration simulation videos are in `videos/`. No numerical results of this prototype are used as final results.
