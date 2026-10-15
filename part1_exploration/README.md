# Part I - Exploration

This part tells the story of how the task, the environment and the reward were found. It is a full part of the work, not only a prelude: the controlled experiments of Part III build directly on what was learned here. The PID controller, which was developed alongside and is just as important, has its own part: [`../part2_pid_baseline/`](../part2_pid_baseline/).

## How to read this part
Go through steps 1 to 5 in order; `99_focus_coil_prototypes` is only supporting material and listed last. Every step folder has a short story at the top, and every experiment folder inside it keeps **everything that belongs to that experiment in one place**: the code, a `results/` folder with the training logs, and a `videos/` folder with the short videos. Every experiment folder also has an `environment/` folder with the model and environment files it ran in, and an `experiment_summary.pdf` that explains the experiment in a few pages (purpose, method, environment, parameters, results, findings). Environment files are copied into every folder on purpose, so that the environment of each experiment is visible.

Names starting with `P` (P1, P2, ...) stand for *preliminary experiments*: the ten exploration experiments, numbered in the order in which they were run. Folders without a P number are earlier or neighbouring runs that explain how the work got there.

| Experiment | Full name |
|---|---|
| P1 | Dense reward in a two-dimensional (2D) plane |
| P2 | Sparse reward in a 2D plane |
| P3 | Tuning the constants of the dense reward in a 2D plane |
| P4 | Two waypoints in a 2D plane |
| P5 | Many waypoints and random start points in a 2D plane |
| P6 | Waypoints in three dimensions (3D) with a curriculum, PPO |
| P7 | Waypoints in 3D from far start points, SAC |
| P8 | Potential-based reward shaping in 3D, SAC |
| P9 | Waypoint reward in 3D, SAC (same task as P8) |
| P10 | Commanded-point steering (the agent commands the field-free point) |

## The steps
| Experiment | Folder | What was tried | Budget / key figure |
|---|---|---|---|
| P1, P2, P3 | [`01_2d_reward_basics`](01_2d_reward_basics/README.md) | Dense reward, sparse reward and reward tuning in a plane (PPO) | 100k, 50k, 3 x 80k steps |
| P4, P5 | [`02_2d_waypoints`](02_2d_waypoints/README.md) | Two waypoints, then many waypoints with random start points | 100k, 150k steps; P5: 8% success |
| P6, P7 | [`03_3d_waypoints`](03_3d_waypoints/README.md) | Waypoints in 3D with PPO and a curriculum (P6), and with SAC from far start points (P7) | 200k steps; 26% and 38% success |
| P8, P9 | [`04_3d_potential_vs_waypoints`](04_3d_potential_vs_waypoints/README.md) | Potential-based shaping against waypoints in 3D (SAC) | 120k steps each |
| P10 | [`05_commanded_point_steering`](05_commanded_point_steering/README.md) | Commanded-point steering with a strict radius and a wall (SAC) | 66% / 0% / 72% in the three tests |
| - | [`99_focus_coil_prototypes`](99_focus_coil_prototypes/README.md) | Earlier focus-coil prototypes (supporting material, can be skipped) | - |

The assignment of folders to P numbers follows the logged values (for example P5 = `p5_random_start_waypoints`, P6 = `p6_waypoints_3d_ppo`, P7 = `p7_far_start_sac`); for P8 and P9 it is only known at folder level.

## Terms used in the folder and file names
| Term | Meaning |
|---|---|
| 2D / 3D | The particle moves in a plane (2D) or in space (3D). |
| Coil-current control | The agent sets the currents of the coils and the magnetic field is computed from them (Biot-Savart law), as in a real scanner. Also called the "full-physics environment". |
| Commanded point | The agent commands the position of the field-free point directly; a simplified environment without the coil currents. |
| 2D, 3D | Two-dimensional (the particle moves in a plane, x and y) and three-dimensional (x, y and z). |
| PPO, SAC | Proximal Policy Optimization and Soft Actor-Critic: the two reinforcement-learning algorithms used. |
| PID | Proportional-integral-derivative controller, a classical controller used as reference. |
| Field-free point (FFP) | The point of the scanner where the strong magnetic field is zero; the particle is pulled towards it. |
| 3D workspace frame | The box-shaped frame of coils around the 3D workspace. Called "cage" in the original file names. |
| Waypoints | Intermediate targets on the straight line from the start to the target; each gives a bonus when reached. |
| PBRS | Potential-based reward shaping. |
| Curriculum | The start distance (or the success radius) grows during the training. |
| Dense / sparse reward | Reward at every step from the distance (dense) or only at success and failure (sparse). |

## Long simulation videos
Simulation videos of 60 s or less are stored in the `videos/` folder of the experiment they belong to. Longer simulation videos are not in the repository (size). They are listed below with their duration and can be provided on request.

| Video | Duration |
|---|---|
| 3D/sac_3d_all50.mp4 | 28 min 13 s |
| sac_2d_2cm_all100.mp4 | 55 min 25 s |
| New 3D/far_7to3.mp4 | 5 min 29 s |
| New 3D/full_simulation_200k.mp4 | 4 min 37 s |
| New 3D/dist_run_200k.mp4 | 4 min 31 s |
| 3D/Goal1_3d_exp7_fixed/far_15.mp4 | 2 min 18 s |
| PID VS RL/RL p/mpi3d_0p5cm.mp4 | 1 min 28 s |
| PID VS RL/RL p/mpi3d_1cm.mp4 | 1 min 27 s |
| 3D/Goal1_3d_exp7_fixed/play_10.mp4 | 1 min 25 s |
| Intermidiate/Rendom 3D/update 2/demo_3d.mp4 | 1 min 18 s |
| full_simulation.mp4 (2D, root) | about 159 MB |
| Intermidiate/rendom/full_simulation.mp4 | about 320 MB |
| Intermidiate/Rendom 3D/update 2/full_simulation.mp4 | about 82 MB |

(The simulation video names are those of the original working folder.)
