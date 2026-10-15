# Reaching a target in 2D and 3D (earliest runs)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

These are the earliest runs on the question 'can the agent reach a target at all?'. In the weekly meetings this was the first assignment, and the scripts were named after it ('goal 1'). To avoid confusion the files are now named after what they do: `reach_2d_*` for the plane, `reach_3d_*` for space, and the reward type (distance or success). The folder holds the SAC scripts with a distance reward and with a success reward in the plane, the first version with simulation video recording, and a PPO script with random 3D start points. Their logs are in `results/`, and the simulation videos of the runs are in `videos/`.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `reach_2d_distance_reward_sac.py` | SAC, reward = distance to the target, episode ends early on success; random start points in the plane. |
| `reach_2d_success_reward_sac.py` | SAC with a success-based task in the plane (success within a radius, 50k-step budget). |
| `reach_2d_success_reward_sac_first_version.py` | Earlier version of the success-based SAC script. |
| `reach_2d_success_reward_sac_with_video.py` | Success-based SAC script that also records videos. |
| `reach_3d_random_start_ppo.py` | PPO with random 3D start points (first step from the plane to space). |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/reach_2d_ppo_progress.csv`
- `results/reach_3d_ppo_progress.csv`

### Simulation videos

- `videos/distance_runs_2d/` (10 files)
- `videos/distance_runs_2d_second_set/` (10 files)
- `videos/reach_target_xy/` (10 files)

Back to the [overview of this part](../README.md).
