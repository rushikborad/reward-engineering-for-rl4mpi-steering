# PID against RL with the commanded point

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

PID and RL act through the same interface (the commanded field-free point), with the same environment, start points, thresholds and episode limit. The environment itself (`mpi3d_env.py`, the model files) is stored in Part I, in `05_commanded_point_steering`, and these scripts find it from there.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_clean.xml` | 3D model without any obstruction. |
| `environment/easy_3d_from2d.xml` | MuJoCo scene (XML) of the environment |
| `environment/easy_3d_obstacle.xml` | MuJoCo scene (XML) of the environment |
| `environment/mpi3d_env.py` | environment module (Python) |
| `environment/mpi3d_obstacle_env.py` | Commanded-point environment with a wall between start and target. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `check.py` | Small check script. |
| `mpi3d_obstacle_train.py` | Training script for the wall environment. |
| `pid_vs_rl.py` | Runs PID and the trained RL agent on the same start points and compares them. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/sac_10mm_wall_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part2_pid_baseline/03_pid_early_trials/pid_vs_rl_commanded_point
python pid_vs_rl.py
```

Back to the [overview of this part](../README.md).
