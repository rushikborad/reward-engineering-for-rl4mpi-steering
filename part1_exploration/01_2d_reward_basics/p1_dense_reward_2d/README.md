# P1 - Dense reward in a two-dimensional (2D) plane

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The very first reward test. A small magnetic particle lies on a table (a plane, so only x and y), the agent sets the coil currents, and the field pushes the particle towards the target. The reward is dense: at every step the agent is told how much closer it got, and it is charged for large and jerky actions. The task counts as solved when the particle is within 2 cm of the target. We trained a PPO agent for 100,000 steps. The log shows that the agent did not manage to finish an episode early. A sparse reward (P2) and a tuning of the constants (P3) were tried next.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo model of the 2D scene: table, magnetic particle (sphere), coils and target. |
| `environment/easy_setup_video.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `ppo_mpi_scanner.py` | PPO training script for the 2D scanner with the dense reward (the P1 run). |
| `ppo_video_mpi_scanner.py` | Same PPO script, but it also records a simulation video of the trained agent. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/p1_ppo_dense_progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/01_2d_reward_basics/p1_dense_reward_2d
python ppo_mpi_scanner.py
```

Back to the [overview of this part](../README.md).
