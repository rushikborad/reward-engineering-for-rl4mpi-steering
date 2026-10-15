# Part III - Controlled experiments

The controlled experiments test the final design of the rewards under one fixed protocol, so that the results are comparable across rewards, algorithms and settings. They build on the exploration ([`../part1_exploration/`](../part1_exploration/)). One folder per experiment, numbered Experiment 0 to 11 (there is no Experiment 4). The PID baseline has its own part, [`../part2_pid_baseline/`](../part2_pid_baseline/). Each folder has its own README with purpose, files, command and result files.

| Folder | Experiment | Algorithms | Research question |
|---|---|---|---|
| `exp00_prototype` | Prototype of the focus-coil scene | SAC / PPO | - |
| `exp01_reward_formulation` | Sparse, dense, PBRS | SAC, PPO | reward design |
| `exp02_constraint_ablation` | Control, smoothness, field-of-view penalties | SAC | RQ2 |
| `exp03_reward_vs_algorithm` | Rewards across algorithms | SAC, PPO | RQ3 |
| `exp05_disturbance_robustness` | Sensor / actuator disturbances | SAC | robustness |
| `exp06_vessel_forces`, `exp06b_vessel_forces_revised` | Gravity, blood flow, roughness | SAC | forces |
| `exp07_vessel_forces_by_reward` | Forces x rewards (pilot, 1 seed) | SAC | forces |
| `exp08_seven_rewards_3d` | Seven rewards in 3D, Batches A/B, Experiment 12 | PPO, SAC | reward design |
| `exp09_seven_rewards_2d` | Seven rewards in 2D | PPO, SAC | reward design |
| `exp10_penalties_at_the_edge` | Constraints that bind | PPO | RQ2 |
| `exp11_hold_test_and_weight_sweeps` | Hold-period test, weight sweeps | PPO | RQ2 |

Common protocol: target (-2, -5, 10) cm; start distance 3-10 cm; success radius 2 cm; 400-step episodes; 200,000 training steps; 5 seeds; 100 deterministic test episodes every 25,000 steps with evaluation seed 10000. Experiments 6, 7 and 12 use target (-2, -3, 10) cm; Experiments 10 and 11 use the edge target (-5, -3, 10) cm.
