# PID under sensor and actuator disturbances

Same four conditions as Experiment 5 (clean, mild, medium, strong): sensor noise, actuator noise, a constant actuator bias and a command delay. The disturbed actuator signal comes from the environment of Experiment 5. The sensor noise is added to the position and velocity that the PID reads (same standard deviations as the observation noise of the learned policies). Reachable target (-2, -3, 10) cm, 100 episodes, evaluation seed 10000.

```
cd part2_pid_baseline/08_pid_disturbances
python pid_disturbances.py
```

About 15 % of the start points lie outside the workspace in this environment, so the success rate is limited to about 85 %, as for the learned policies of Experiment 5.
