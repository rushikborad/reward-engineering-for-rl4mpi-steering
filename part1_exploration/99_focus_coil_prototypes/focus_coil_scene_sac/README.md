# Focus-coil scene trained with SAC

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

Scene with focus-field coils. It has an environment, a training script, a rendering script, the XML scene and a picture of it.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/mpi_focus_env.py` | environment module (Python) |
| `environment/mpi_focus_scene.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `focus_scene.png` | Picture of the focus-coil scene. |
| `mpi_focus_train.py` | Training script for the focus-coil environment. |
| `render_my_model.py` | Renders a simulation video of a trained model at its true positions. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/sac_focus_200k_progress.csv`
- `results/sac_focus_run3_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

No simulation video was kept for this experiment.

Back to the [overview of this part](../README.md).
