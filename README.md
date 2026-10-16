# Reward Engineering for RL4MPI Steering

Master's thesis **Reward Engineering for RL4MPI Steering** by **Rushik Borad**, student of University of Koblenz.
Supervisors: Prof. Dr. Anselm von Gladiß, M.Sc. Jan Herschel, Department of Computer Science, University of Koblenz, Health Data Intelligence Group.

**Read this first:** every folder contains an `experiment_summary.pdf` (step and part folders: `overview.pdf`) that explains in a few pages what was done, why, in which environment, with which parameters, and what the result says.

## Description
This repository contains the simulation environment and all experiment code of the project. A magnetic particle is steered through a MuJoCo model of a magnetic particle imaging (MPI) scanner with drive and focus coils. A reinforcement-learning agent (SAC or PPO) sets the coil currents; the project studies how the **reward design** (sparse, dense, potential-based shaping, waypoint, shell, well, rings), **constraint penalties** (control magnitude, smoothness, field of view), **disturbances** and **environmental forces** affect learning and steering accuracy, with a PID controller as classical baseline, which is also compared directly with the learned policies.

## Repository structure
The work has three parts of equal importance: the **exploration** (Part I), in which the task, the environment and the rewards were developed step by step, the **Proportional-Integral-Derivative (PID) baseline** (Part II), a classical controller that serves as reference, and the **controlled experiments** (Part III), which compare the final reward designs under one fixed protocol.

```
part1_exploration/             Part I: exploration, five steps (P1-P10) + prototypes
  01_2d_reward_basics/           dense, sparse and tuned rewards in a plane
  02_2d_waypoints/               waypoint rewards in a plane
  03_3d_waypoints/               waypoint rewards in 3D
  04_3d_potential_vs_waypoints/  potential-based shaping against waypoints in 3D
  05_commanded_point_steering/   commanded-point steering with a strict radius and a wall
  99_focus_coil_prototypes/      earlier focus-coil prototypes (supporting material, can be skipped)
part2_pid_baseline/            Part II: PID baseline (all PID files are here)
part3_experiments/             Part III: controlled experiments 0-11
```

**How the folders are organised.** Every experiment has its own folder with its code, an `environment/` folder (the MuJoCo model and environment module(s) the experiment runs in), a `results/` folder with the logs, a `videos/` folder with the short simulation videos, a README that lists each file, and an `experiment_summary.pdf` that explains the experiment in a few pages. Environment files are deliberately copied into every experiment folder, so that you see immediately which environment an experiment used; if an environment file is edited, all copies must be edited. Start with the PDF or the README of a part and open the experiment folders one by one.

## Part I - Exploration
| Experiment | Folder | Content |
|---|---|---|
| P1, P2, P3 | [`01_2d_reward_basics`](part1_exploration/01_2d_reward_basics) | Dense and sparse reward in a plane, reward tuning with a shrinking success radius |
| P4, P5 | [`02_2d_waypoints`](part1_exploration/02_2d_waypoints) | Two waypoints, then many waypoints with random start points |
| P6, P7 | [`03_3d_waypoints`](part1_exploration/03_3d_waypoints) | Waypoints in 3D with PPO and a curriculum, and with SAC from far start points |
| P8, P9 | [`04_3d_potential_vs_waypoints`](part1_exploration/04_3d_potential_vs_waypoints) | Potential-based shaping and waypoints with the same setting |
| P10 | [`05_commanded_point_steering`](part1_exploration/05_commanded_point_steering) | Commanded-point steering with a strict success radius and a wall |
| - | [`99_focus_coil_prototypes`](part1_exploration/99_focus_coil_prototypes) | First scenes with focus coils |

Overview with budgets, key figures and a glossary of the terms: [`part1_exploration/README.md`](part1_exploration/README.md).

## Part II - PID baseline
| Folder | Content |
|---|---|
| [`01_pid_3d_waypoint_baseline`](part2_pid_baseline/01_pid_3d_waypoint_baseline) | PID with waypoints in 3D: 77.0% (385 of 500 episodes) |
| [`02_pid_3d_target_above_centre`](part2_pid_baseline/02_pid_3d_target_above_centre) | The same with the target at z = +5 cm: 74.8% |
| [`03_pid_early_trials`](part2_pid_baseline/03_pid_early_trials) | Earlier PID scripts, PID for the focus-coil prototypes and PID-against-RL comparisons |
| [`04_pid_final_environment_3d`](part2_pid_baseline/04_pid_final_environment_3d), [`05_pid_final_environment_2d`](part2_pid_baseline/05_pid_final_environment_2d) | PID in the final environment, same start points as the RL runs |
| [`06_pid_targets`](part2_pid_baseline/06_pid_targets) | PID on the main, reachable and edge targets in 3D and 2D |
| [`07_pid_hold_test`](part2_pid_baseline/07_pid_hold_test) | PID hold test: accuracy and smoothness after arrival |
| [`08_pid_disturbances`](part2_pid_baseline/08_pid_disturbances) | PID under sensor and actuator disturbances |
| [`09_pid_vessel_forces`](part2_pid_baseline/09_pid_vessel_forces) | PID with blood flow, gravity and roughness |
| [`10_pid_gain_search`](part2_pid_baseline/10_pid_gain_search) | Optuna search of the PID gains compared with the hand-tuned gains |

## Part III - Controlled experiments
| Folder | Experiment | Algorithms |
|---|---|---|
| [`exp00_prototype`](part3_experiments/exp00_prototype) | Focus-coil prototype | SAC / PPO |
| [`exp01_reward_formulation`](part3_experiments/exp01_reward_formulation) | Sparse, dense and PBRS rewards | SAC, PPO |
| [`exp02_constraint_ablation`](part3_experiments/exp02_constraint_ablation) | Control, smoothness and field-of-view penalties | SAC |
| [`exp03_reward_vs_algorithm`](part3_experiments/exp03_reward_vs_algorithm) | Rewards across algorithms | SAC, PPO |
| [`exp05_disturbance_robustness`](part3_experiments/exp05_disturbance_robustness) | Sensor and actuator disturbances | SAC |
| [`exp06_vessel_forces`](part3_experiments/exp06_vessel_forces), [`exp06b_vessel_forces_revised`](part3_experiments/exp06b_vessel_forces_revised) | Gravity, blood flow and roughness | SAC |
| [`exp07_vessel_forces_by_reward`](part3_experiments/exp07_vessel_forces_by_reward) | Forces under different rewards (pilot) | SAC |
| [`exp08_seven_rewards_3d`](part3_experiments/exp08_seven_rewards_3d) | Seven reward designs in 3D, further batches | PPO, SAC |
| [`exp09_seven_rewards_2d`](part3_experiments/exp09_seven_rewards_2d) | Seven reward designs in 2D | PPO, SAC |
| [`exp10_penalties_at_the_edge`](part3_experiments/exp10_penalties_at_the_edge) | Constraint penalties at the edge of the workspace | PPO |
| [`exp11_hold_test_and_weight_sweeps`](part3_experiments/exp11_hold_test_and_weight_sweeps) | Hold test and penalty-weight sweeps | PPO |


## Terms and abbreviations
2D / 3D: two- and three-dimensional (the particle moves in a plane or in space). P1 to P10: the exploration experiments of Part I (P = preliminary), numbered in the order they were run. PPO: Proximal Policy Optimization; SAC: Soft Actor-Critic (reinforcement-learning algorithms). PBRS: potential-based reward shaping. PID: Proportional-Integral-Derivative controller. MPI: magnetic particle imaging. A full list with explanations is in `part1_exploration/README.md`.

## Installation
Python 3.10 or newer is recommended.
```bash
git clone https://gitlab.uni-koblenz.de/health-data-intelligence/magnetic-particle-imaging/reward-engineering-for-rl4mpi-steering.git
cd reward-engineering-for-rl4mpi-steering
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
For GPU training, install the matching PyTorch build first (see pytorch.org). All experiments also run on the CPU. The simulations use [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org) and [Stable-Baselines3](https://stable-baselines3.readthedocs.io); `pip install -r requirements.txt` installs them.

## Usage
Every experiment script is run from its own folder; it finds the environment in its own `environment/` folder automatically.
```bash
cd part3_experiments/exp01_reward_formulation
python train_experiment1.py --algo sac --steps 200000 --seeds 0 1 2 3 4
# quick test (a few minutes)
python train_experiment1.py --algo sac --steps 10000 --seeds 0 --eval-episodes 20
```
Experiments 8-11 contain a `check_setup*.py` that verifies the installation and the environment before a long run, and Windows `.bat` / `.ps1` files that start the runs in several windows in parallel.

Training output (models, TensorBoard logs, checkpoints and per-run CSVs) is written next to the script into `experimentN_results/`, `experimentN_models/`, `experimentN_tb/` and `experimentN_ckpt/` and is not tracked by git. The summary CSVs and configuration files of the reported runs are in the `results/` folder of each experiment. Training curves can be viewed with `tensorboard --logdir experimentN_tb`.




## Authors
Rushik Borad, Department of Computer Science, University of Koblenz. Supervision: Prof. Dr. Anselm von Gladiß and M.Sc. Jan Herschel, Health Data Intelligence Group, University of Koblenz.
