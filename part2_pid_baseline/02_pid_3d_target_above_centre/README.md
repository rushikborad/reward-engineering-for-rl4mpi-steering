# PID baseline with waypoints in 3D (target above the middle plane)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The same experiment as [`01_pid_3d_waypoint_baseline`](../01_pid_3d_waypoint_baseline/README.md), with one change: the target is at (-5, -5, +5) cm instead of (-5, -5, -5) cm. Over 500 episodes, 374 were successful: **74.8 %**.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | MuJoCo model with the target at z = +5 cm. It differs from the model of folder 01, so it is stored here. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `pid_experiment.py` | The experiment (same as in folder 01, with the new target). |
| `record_multi.py` | Records ten PID runs into one video. |
| `record_video.py` | Records one PID episode to a video. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/results.csv`

### Simulation videos

- `videos/pid_10runs.mp4`
- `videos/pid_run_z+5.mp4`
- `videos/run.mp4`

Back to the [overview of this part](../README.md).
