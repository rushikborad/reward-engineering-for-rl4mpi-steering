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
| [`06_pid_targets/`](06_pid_targets/README.md) | PID on the main, reachable and edge targets in the final 3D and 2D environments, 100 start points each | PID in the final 3D and 2D environments |
| [`07_pid_hold_test/`](07_pid_hold_test/README.md) | PID hold test: accuracy and smoothness of the commands during 100 steps after arrival | PID in the final 3D and 2D environments |
| [`08_pid_disturbances/`](08_pid_disturbances/README.md) | PID under sensor noise, actuator noise, actuator bias and command delay (clean, mild, medium, strong) | Disturbance environment of Experiment 5 |
| [`09_pid_vessel_forces/`](09_pid_vessel_forces/README.md) | PID with blood flow, gravity and roughness (clean, gravity, blood, roughness, combined) | Force environments of Experiments 6b and 7 |
| [`10_pid_gain_search/`](10_pid_gain_search/README.md) | Optuna search of the four PID gains (50 trials) compared with the hand-tuned gains | PID in the final 3D environment |

The file [`pid_controller.py`](pid_controller.py) is the PID controller class itself (`PID3D`): a proportional-integral-derivative controller on the position error that computes the commanded field-free point. The final-environment experiments (04 to 10) and the focus-coil rendering script use it. The file [`pid_eval_common.py`](pid_eval_common.py) holds the episode loop and the metrics shared by the experiments 06 to 10.

## Run (final environment)
```bash
cd part2_pid_baseline/04_pid_final_environment_3d
python pid_experiment8.py --episodes 100
```
The script finds its environment in the `environment/` folder next to it and the controller (`pid_controller.py`) in this part by itself. Results are written to `experiment8_results/pid_episodes.csv` next to where it is started; the result files of the reported runs are in the `results/` folder of each final-environment folder.

## Run (experiments 06 to 10)
```bash
cd part2_pid_baseline/06_pid_targets
python pid_targets.py
```
The same pattern applies to `07_pid_hold_test/pid_hold_test.py`, `08_pid_disturbances/pid_disturbances.py`, `09_pid_vessel_forces/pid_vessel_forces.py` and `10_pid_gain_search/pid_gain_search.py` (the last one needs `pip install optuna`). All use the start points of evaluation seed 10000, so that they match the learned policies of Part III; the results are written to the `results/` folder of each experiment.

## Some scripts use files from Part I
Every PID folder has its own `environment/` folder with the model and environment files it ran in (copies of the files of the matching Part I or Part III experiment), so that you can see which environment each PID run used. Each folder also has an `experiment_summary.pdf`.
