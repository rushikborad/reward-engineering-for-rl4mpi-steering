# P5 - Many waypoints, random starts (version 2)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

A later version of the P5 reward. A simulation video of seven episodes of the trained agent is in `videos/`.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `random_intermediate_reward_2.py` | Version 2 of the random-start waypoint reward. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

- `videos/rir2_7episodes.mp4`

### How to run

```bash
cd part1_exploration/02_2d_waypoints/p5_random_start_waypoints_v2
python random_intermediate_reward_2.py
```

Back to the [overview of this part](../README.md).
