# P6 - Waypoints in 3D with a curriculum (PPO)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

Waypoints in 3D with PPO. The success condition is 'touching' the target (13 mm), there is a potential-based term and a close-range term, and the terminal bonus is 50. The start points are taken from a shell around the target that grows by a curriculum. 200,000 steps; 26% success in the thesis table.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_cage.xml` | 3D model with the frame of coils (the 'cage') around the workspace. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `cage_3d_improved.py` | Improved 3D script: touching threshold, close-range term, terminal bonus, curriculum (P6). |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/03_3d_waypoints/p6_waypoints_3d_ppo
python cage_3d_improved.py
```

Back to the [overview of this part](../README.md).
