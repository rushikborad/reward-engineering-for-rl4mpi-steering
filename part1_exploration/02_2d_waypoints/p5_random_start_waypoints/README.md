# P5 - Many waypoints and random start points in a 2D plane

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The idea of P4 is extended. The start point is now random (7-13 cm from the target) and a waypoint is placed every 2 mm, each worth 0.5. PPO, 150,000 steps. This is the run that is reported as P5 (8% success).

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo model of the 2D scene: table, magnetic particle (sphere), coils and target. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `random_intermediate_reward.py` | PPO with waypoints and random start points in the plane. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/02_2d_waypoints/p5_random_start_waypoints
python random_intermediate_reward.py
```

Back to the [overview of this part](../README.md).
