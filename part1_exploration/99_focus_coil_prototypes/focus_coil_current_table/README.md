# Focus-coil current table

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

Environment and training script in which the focus-coil currents come from a table. It uses the scene file of `focus_coil_scene_sac`.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/focus_current_table.npz` | table of focus-coil currents used by the environment |
| `environment/focus_env.py` | environment module (Python) |
| `environment/mpi_focus_scene.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `focus_train.py` | Training script for it. It uses the scene file of `focus_coil_scene_sac`. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/sac_focus_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

No simulation video was kept for this experiment.

Back to the [overview of this part](../README.md).
