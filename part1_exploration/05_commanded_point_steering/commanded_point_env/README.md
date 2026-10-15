# P10 - Commanded-point steering

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

A simplified environment: instead of setting coil currents, the agent directly commands where the field-free point should be. SAC with a success radius of 5 mm reached 66%; with a wall between start and target and a 10 mm radius it reached 0%; with a spawn curriculum it reached 72%. The PID comparison for this environment is in Part II (`part2_pid_baseline/03_pid_early_trials/pid_vs_rl_commanded_point`).

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_from2d.xml` | 3D model derived from the 2D scene (with the table). |
| `environment/mpi3d_env.py` | Environment in which the agent commands the field-free point directly (commanded point). |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `mpi3d_render.py` | Renders simulation videos of a trained commanded-point agent. |
| `mpi3d_train_tb.py` | SAC training with TensorBoard logging for the commanded-point environment. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/ppo_10mm_run1_progress.csv`
- `results/ppo_10mm_run2_progress.csv`
- `results/sac_10mm_progress.csv`
- `results/sac_5mm_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

- `videos/mpi3d_2cm.mp4`

### How to run

```bash
cd part1_exploration/05_commanded_point_steering/commanded_point_env
python mpi3d_train_tb.py
```

Back to the [overview of this part](../README.md).
