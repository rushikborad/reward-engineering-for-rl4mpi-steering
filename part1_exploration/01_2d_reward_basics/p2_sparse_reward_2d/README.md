# P2 - Sparse reward in a two-dimensional (2D) plane

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The same task as P1, but now the agent only receives a reward when it succeeds or fails and nothing in between. This is the 'pure' version of the task. PPO was trained for 50,000 steps; the outcome is reported in Chapter 5.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `ppo_sparse.py` | PPO training script with the sparse reward (success/failure only). |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/p2_ppo_sparse_progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

### How to run

```bash
cd part1_exploration/01_2d_reward_basics/p2_sparse_reward_2d
python ppo_sparse.py
```

Back to the [overview of this part](../README.md).
