# PID in the final 2D environment

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

This is the PID baseline in the environment of [Experiment 9](../../part3_experiments/exp09_seven_rewards_2d/README.md). It uses the same target, start distance, success radius and episode length, and the same 100 evaluation start points (evaluation seed 10000) as every trained reward, so the numbers can be compared directly.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_focus_coils.xml` | MuJoCo scene (XML) of the environment |
| `environment/experiment8_env.py` | environment module (Python) |
| `environment/experiment9_env.py` | environment module (Python) |
| `environment/mpi3d_focus_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `pid_experiment9.py` | Runs the PID controller for the 100 test episodes and writes one row per episode. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/pid_episodes.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part2_pid_baseline/05_pid_final_environment_2d
python pid_experiment9.py --episodes 100
```
The run writes `experiment9_results/pid_episodes.csv` next to where it is started.

Back to the [overview of this part](../README.md).
