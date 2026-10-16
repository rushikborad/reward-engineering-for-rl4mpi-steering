# PID gain search

Optuna (TPE sampler, 50 trials) searches Kp, Kd, Ki and the braking gain on the main target in 3D. The cost is the mean number of steps, with 800 for a failed episode. The search uses its own 100 start points (seed 20000), and the best gains are tested on the usual 100 start points (seed 10000) and compared with the hand-tuned gains.

```
cd part2_pid_baseline/10_pid_gain_search
pip install optuna
python pid_gain_search.py --trials 50
```

Writes `results/pid_gain_search_summary.csv`, `results/pid_gain_search_trials.csv` and `results/best_gains.json`.
