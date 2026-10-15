# P5 - Many waypoints, random starts (version 3 with curriculum)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

Adds a 13 mm touching threshold and a curriculum: training begins with short start distances, and they grow over time.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `random_intermediate_reward_3.py` | Version 3: adds a touching threshold and a start-distance curriculum. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/02_2d_waypoints/p5_random_start_waypoints_v3_curriculum
python random_intermediate_reward_3.py
```

Back to the [overview of this part](../README.md).
