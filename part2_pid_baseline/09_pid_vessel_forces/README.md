# PID with vessel forces

Same five force conditions as Experiments 6 and 7 (clean, gravity, blood, roughness, combined) with the same force parameters. Reachable target (-2, -3, 10) cm, 100 episodes, evaluation seed 10000.

```
cd part2_pid_baseline/09_pid_vessel_forces
python pid_vessel_forces.py
```

`environment_fixed` is the environment of Experiment 6b (start points outside the workspace are rejected). `environment_original` is the environment of Experiment 7 (about 15 % of the start points are outside the workspace, so the success rate is limited to about 85 %). Both are run; compare the original one with Experiment 7 and the fixed one with Experiment 6b.
