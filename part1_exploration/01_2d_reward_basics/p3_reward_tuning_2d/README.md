# P3 - Tuning the dense-reward constants in a 2D plane

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

After P1 and P2 we asked: can we find better constants for the dense reward? These scripts search for good values of the five reward constants (a grid search and an Optuna search) and then train in three stages with a shrinking success radius (2 cm, then 1 cm, then 5 mm with the particle at rest), 80,000 steps per stage. `results/` holds one log per stage and the three logs joined. In the very first meeting notes this was called 'goal 2' (the second assignment: tune the reward constants). The files are therefore now named `reward_tuning_*`.

> In early meeting notes this was called 'goal 2' (second assignment: tune the reward constants).

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `reward_tuning_2d.py` | First version of the reward-constant tuning (grid search / Optuna) for the 2D scanner. |
| `reward_tuning_2d_v2.py` | Second version of the tuning script, used for the three-stage training of P3. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/p3_reward_tuning_progress.csv`
- `results/p3_reward_tuning_stage1_progress.csv`
- `results/p3_reward_tuning_stage2_progress.csv`
- `results/p3_reward_tuning_stage3_progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/01_2d_reward_basics/p3_reward_tuning_2d
python reward_tuning_2d_v2.py --train --timesteps 80000
```

Back to the [overview of this part](../README.md).
