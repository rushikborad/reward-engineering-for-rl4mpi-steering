# Step 3 - Waypoints in 3D (P6, P7)

Here the particle leaves the table and moves in space, inside a frame of coils around the workspace. The waypoint idea of step 2 is carried over: PPO with a curriculum (P6) and SAC from far start points (P7). The folders `3d_workspace_*` and `coil_frame_3d_random_start_reward` are the first 3D models and scripts that led there; the two `pbrs_*` folders are tests with potential-based shaping.

Every experiment folder below contains its own code, its `results/` and its `videos/` (where they exist), plus a README that lists each file.

| Folder | Experiment | What it is |
|---|---|---|
| [`coil_frame_3d_basic_model/`](coil_frame_3d_basic_model/README.md) | - | Basic three-dimensional (3D) coil-frame model |
| [`coil_frame_3d_updated_model/`](coil_frame_3d_updated_model/README.md) | - | Updated 3D coil-frame model |
| [`coil_frame_3d_random_start_reward/`](coil_frame_3d_random_start_reward/README.md) | - | 3D coil-frame model with random start points |
| [`p6_waypoints_3d_ppo/`](p6_waypoints_3d_ppo/README.md) | P6 | P6 - Waypoints in 3D with a curriculum (PPO) |
| [`p7_far_start_sac/`](p7_far_start_sac/README.md) | P7 | P7 - Waypoints in 3D from far start points (SAC) |
| [`p7_far_start_sac_easy_variant/`](p7_far_start_sac_easy_variant/README.md) | P7 (variant) | P7 - Waypoints in 3D (easier variant) |
| [`pbrs_negative_z_target/`](pbrs_negative_z_target/README.md) | - | Potential-based reward shaping (PBRS), target below the middle plane |
| [`pbrs_negative_z_touching/`](pbrs_negative_z_touching/README.md) | - | PBRS, target below the middle plane, success on touching |

Back to [Part I](../README.md).
