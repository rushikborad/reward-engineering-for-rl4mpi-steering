# P8 and P9 - Potential-based shaping (P8) against waypoints (P9) in 3D

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The comparison of potential-based shaping (P8) and waypoints every 2 cm (P9), with the target inside the region that the coils can reach. SAC, 120,000 steps each. The folder keeps the scripts of the runs; the assignment of P8 and P9 to single scripts is only known at the level of this folder. The five simulation videos show successful runs.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | MuJoCo scene (XML) of the environment |
| `environment/fullphys.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `play_trained_model.py` | Plays and records a trained model; it imports the coil-current environment `fullphys` from `environment/`. |
| `reach_3d_sac_precision_touch.py` | Run with a strict 'touch the target' success condition. |
| `reach_3d_sac_reachable_variant_1.py` | Variant 1 with the reachable target. |
| `reach_3d_sac_reachable_variant_2.py` | Variant 2 with the reachable target. |
| `reach_3d_sac_run7_fixed.py` | Run 7 with a bug fixed. |
| `reach_3d_sac_run7_reachable.py` | Run 7 with the target placed inside the reachable region. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/p8_potential_based_progress.csv`
- `results/p9_waypoints_progress.csv`
- `results/run_fixed_progress.csv`
- `results/run_precision_touch_progress.csv`
- `results/run_reachable_progress.csv`
- `results/run_variant_1_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

`p8_potential_based_progress.csv` (P8) and `p9_waypoints_progress.csv` (P9) are two logged runs of `reach_3d_sac_reachable_variant_2.py`; the reward switch is `USE_WAYPOINTS`.

### Simulation videos

- `videos/exp1_far_success.mp4`
- `videos/exp1_success.mp4`
- `videos/exp2_success.mp4`
- `videos/exp3_success.mp4`
- `videos/pbrs_success.mp4`

### Good to know

`play_trained_model.py` imports the coil-current environment as the module `fullphys`; it is in `environment/fullphys.py` (the same environment as in `reach_3d_sac_precision_touch.py`).

Back to the [overview of this part](../README.md).
