# P4 - Two waypoints in a 2D plane

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

Waypoints are intermediate targets on the straight line from the start to the target. The agent gets a bonus of 10 each time it reaches one. Here there are only two of them. PPO, 100,000 steps.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo model of the 2D scene: table, magnetic particle (sphere), coils and target. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `intermediate_reward.py` | PPO with waypoints (intermediate rewards) on the way to the target in the plane. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/02_2d_waypoints/p4_two_waypoints
python intermediate_reward.py
```

Back to the [overview of this part](../README.md).
