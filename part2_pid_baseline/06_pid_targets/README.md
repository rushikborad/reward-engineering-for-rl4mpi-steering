# PID baseline on three targets, 3D and 2D

Evaluates the PID controller of `../pid_controller.py` (Kp 1.4, Ki 0, Kd 0.8, braking 2.0) in the final 3D and 2D environments on the main target (-2, -5, 10) cm, the reachable target (-2, -3, 10) cm and the edge target (-5, -3, 10) cm. 100 episodes per setting, start points from evaluation seed 10000, success radius 2 cm, 400 steps.

```
cd part2_pid_baseline/06_pid_targets
python pid_targets.py
```

Writes `results/pid_targets_summary.csv` and one episode file per setting. The reachable-target settings use the environment of Experiments 8 and 9, in which about 15 % of the start points of the reachable target lie outside the workspace; the 2D reachable and edge targets have no trained counterpart.
