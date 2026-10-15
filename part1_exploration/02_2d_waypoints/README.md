# Step 2 - Waypoints in a plane (P4, P5)

The dense reward alone did not work well, so we gave the agent small stepping stones: waypoints on the way to the target. First two waypoints (P4), then many of them with random start points (P5). Several versions of P5 exist; the main one is `p5_random_start_waypoints`, the others are later or alternative versions.

Every experiment folder below contains its own code, its `results/` and its `videos/` (where they exist), plus a README that lists each file.

| Folder | Experiment | What it is |
|---|---|---|
| [`p4_two_waypoints/`](p4_two_waypoints/README.md) | P4 | P4 - Two waypoints in a 2D plane |
| [`p4_two_waypoints_second_run/`](p4_two_waypoints_second_run/README.md) | P4 (repeat) | P4 - Two waypoints in a 2D plane (second run) |
| [`p5_random_start_waypoints/`](p5_random_start_waypoints/README.md) | P5 | P5 - Many waypoints and random start points in a 2D plane |
| [`p5_random_start_waypoints_variant/`](p5_random_start_waypoints_variant/README.md) | P5 (other) | P5 - Many waypoints, random starts (alternative script) |
| [`p5_random_start_waypoints_v2/`](p5_random_start_waypoints_v2/README.md) | P5 (version 2) | P5 - Many waypoints, random starts (version 2) |
| [`p5_random_start_waypoints_v3_curriculum/`](p5_random_start_waypoints_v3_curriculum/README.md) | P5 (version 3) | P5 - Many waypoints, random starts (version 3 with curriculum) |

Back to [Part I](../README.md).
