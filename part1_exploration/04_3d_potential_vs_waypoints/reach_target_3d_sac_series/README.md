# Reaching a target in 3D with SAC (series of scripts)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

A series of closely related SAC scripts for reaching a target in the 3D workspace from random start points. In the meetings this task was called 'goal 1d'. The scripts differ in small details of the reward and in extra diagnostic output; they are numbered because that is how they were created. The 50 simulation videos in `videos/distance_runs_3d/` show the trained agent for 50 different start distances.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `reach_3d_sac.py` | SAC, 3D, random start points in the whole workspace volume; the base script of the series. |
| `reach_3d_sac_diagnostic_a.py` | Version with extra diagnostic printouts (a). |
| `reach_3d_sac_diagnostic_b.py` | Version with extra diagnostic printouts (b). |
| `reach_3d_sac_run6.py` | The script of series run 6. |
| `reach_3d_sac_variant_1.py` | Variant 1 of the 3D SAC script. |
| `reach_3d_sac_variant_2.py` | Variant 2 of the 3D SAC script. |
| `reach_3d_sac_variant_3.py` | Variant 3 of the 3D SAC script. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/reach_3d_sac_progress.csv`
- `results/run6_progress.csv`
- `results/variant_1_progress.csv`
- `results/variant_2_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

- `videos/distance_runs_3d/` (50 files)

Back to the [overview of this part](../README.md).
