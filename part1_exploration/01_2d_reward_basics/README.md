# Step 1 - Reward basics in a plane (P1-P3)

This is where everything started. A small magnetic particle lies on a table, the agent sets the coil currents, and the question is simply: how should the reward look so that the agent learns to bring the particle to a target? We tried a dense reward (P1), a sparse reward (P2), and then tuned the constants of the dense reward (P3).

Read the folders from top to bottom: P1, P2, P3 are the three numbered experiments; `reach_target_2d_and_3d` holds earlier runs on the same question. The folder `99_supporting_material` is listed last on purpose - it contains only first scripts, helper tools and older copies, no experiments.

Every experiment folder below contains its own code, its `results/` and its `videos/` (where they exist), plus a README that lists each file.

| Folder | Experiment | What it is |
|---|---|---|
| [`p1_dense_reward_2d/`](p1_dense_reward_2d/README.md) | P1 | P1 - Dense reward in a two-dimensional (2D) plane |
| [`p2_sparse_reward_2d/`](p2_sparse_reward_2d/README.md) | P2 | P2 - Sparse reward in a two-dimensional (2D) plane |
| [`p3_reward_tuning_2d/`](p3_reward_tuning_2d/README.md) | P3 | P3 - Tuning the dense-reward constants in a 2D plane |
| [`reach_target_2d_and_3d/`](reach_target_2d_and_3d/README.md) | - | Reaching a target in 2D and 3D (earliest runs) |
| [`99_supporting_material/`](99_supporting_material/README.md) | - | Supporting material of step 1 |

Back to [Part I](../README.md).
