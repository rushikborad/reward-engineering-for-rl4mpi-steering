# Part II - Proportional-Integral-Derivative (PID) baseline

A classical Proportional-Integral-Derivative (PID) controller is the reference against which the learning agents are measured. It was requested by the supervisors and is a result in its own right, as important as the experiments. It was developed alongside the exploration, and later run again in the final environment from the same start points as every trained reward.

Everything that is about PID is in this part and only here: the controller, its experiments, its simulation videos, and the PID scripts that used to be mixed into the exploration folders.

| Folder | What it is | Environment |
|---|---|---|
| [`01_pid_3d_waypoint_baseline/`](01_pid_3d_waypoint_baseline/README.md) | PID that follows waypoints every 2 cm; target (-5, -5, -5) cm, start distance 7-14 cm, success on touching. 500 episodes: **77.0 %** (385 of 500) | PID baseline with waypoints in 3D (target below the middle plane) |
| [`02_pid_3d_target_above_centre/`](02_pid_3d_target_above_centre/README.md) | The same experiment with the target at (-5, -5, +5) cm. 500 episodes: **74.8 %** | PID baseline with waypoints in 3D (target above the middle plane) |
| [`03_pid_early_trials/`](03_pid_early_trials/README.md) | Earlier PID scripts and PID-against-RL comparisons, each in its own folder with its simulation videos | Early PID trials |
| [`04_pid_final_environment_3d/`](04_pid_final_environment_3d/README.md) | PID in the final 3D environment, same 100 start points as the RL runs | PID in the final 3D environment |
| [`05_pid_final_environment_2d/`](05_pid_final_environment_2d/README.md) | PID in the final 2D environment | PID in the final 2D environment |

The file [`pid_controller.py`](pid_controller.py) is the PID controller class itself (`PID3D`): a proportional-integral-derivative controller on the position error that computes the commanded field-free point. The final-environment experiments (04, 05) and the focus-coil rendering script use it.

## Run (final environment)
```bash
cd part2_pid_baseline/04_pid_final_environment_3d
python pid_experiment8.py --episodes 100
```
The script finds its environment in the `environment/` folder next to it and the controller (`pid_controller.py`) in this part by itself. Results are written to `experiment8_results/pid_episodes.csv` next to where it is started; the result files of the reported runs are in the `results/` folder of each final-environment folder.

## Some scripts use files from Part I
Every PID folder has its own `environment/` folder with the model and environment files it ran in (copies of the files of the matching Part I or Part III experiment), so that you can see which environment each PID run used. Each folder also has an `experiment_summary.pdf`.
