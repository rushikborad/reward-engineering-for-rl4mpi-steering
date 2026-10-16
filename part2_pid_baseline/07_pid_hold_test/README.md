# PID hold test

Same hold protocol as `part3_experiments/exp11_hold_test_and_weight_sweeps/hold_eval.py`: after the first arrival within 2 cm the episode continues for 100 more steps, and the distance and the change of the action are recorded. Main target, 3D and 2D, 100 episodes, evaluation seed 10000.

```
cd part2_pid_baseline/07_pid_hold_test
python pid_hold_test.py
```

Writes `results/pid_hold_summary.csv` with the same columns as `hold_summary_main.csv` of Experiment 11.
