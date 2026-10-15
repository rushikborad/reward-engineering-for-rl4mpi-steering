# PID baseline with waypoints in 3D (target below the middle plane)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

This is the PID baseline that was requested by the supervisors. The controller steers the particle along a straight path to the target, with an intermediate target every 2 cm. The start point is random, 7-14 cm from the fixed target (-5, -5, -5) cm, and an episode counts as a success when the particle touches the target. Over 500 episodes (seed 0), 385 were successful: **77.0 %**.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `pid_experiment.py` | The experiment: `python pid_experiment.py --episodes 500 --seed 0 --csv results/results.csv` |
| `record_multi_spline.py` | Records ten PID runs (spanning four distance bands) into one video. |
| `record_video.py` | Records one PID episode to a video. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/results.csv`

### Simulation videos

- `videos/far.mp4`
- `videos/pid_10runs_spline.mp4`
- `videos/pid_run.mp4`
- `videos/run.mp4`

Back to the [overview of this part](../README.md).
