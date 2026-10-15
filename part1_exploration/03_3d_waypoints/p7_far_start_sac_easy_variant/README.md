# P7 - Waypoints in 3D (easier variant)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

An easier variant of the P7 script that was tried first.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_cage.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `sac_3d_far_spawn.py` | An easier variant of the P7 script (shorter start distances). |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/03_3d_waypoints/p7_far_start_sac_easy_variant
python sac_3d_far_spawn.py
```

Back to the [overview of this part](../README.md).
