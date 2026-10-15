# Commanded-point steering with a wall (earlier version)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The first wall (obstacle) environment and its training script. A later version of these two files, used for the PID comparison, is in Part II.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_obstacle.xml` | 3D model with the wall. |
| `environment/mpi3d_env.py` | environment module (Python) |
| `environment/mpi3d_obstacle_env.py` | Commanded-point environment with a wall between start and target. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `mpi3d_obstacle_train.py` | Training script for the wall environment. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/sac_10mm_wall_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

No simulation video was kept for this experiment.

Back to the [overview of this part](../README.md).
