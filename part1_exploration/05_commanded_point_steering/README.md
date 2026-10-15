# Step 5 - Commanded-point steering (P10)

A simplified view of the problem: instead of coil currents, the agent commands the position of the field-free point directly. This made learning easier and allowed a test with a wall between start and target. The PID comparison for this environment is in Part II.

Every experiment folder below contains its own code, its `results/` and its `videos/` (where they exist), plus a README that lists each file.

| Folder | Experiment | What it is |
|---|---|---|
| [`commanded_point_env/`](commanded_point_env/README.md) | P10 | P10 - Commanded-point steering |
| [`commanded_point_success_radius_runs/`](commanded_point_success_radius_runs/README.md) | - | Commanded-point steering: training and simulation videos for different success radii |
| [`commanded_point_with_wall/`](commanded_point_with_wall/README.md) | - | Commanded-point steering with a wall (earlier version) |

Back to [Part I](../README.md).
