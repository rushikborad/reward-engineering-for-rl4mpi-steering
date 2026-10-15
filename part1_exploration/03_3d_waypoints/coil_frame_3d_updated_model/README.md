# Updated 3D coil-frame model

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

An update of the 3D model and script.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | 3D MuJoCo model: workspace, coils, particle that can move in x, y and z. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `update2_3d.py` | Updated version of the first 3D script. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

No simulation video was kept for this experiment.

Back to the [overview of this part](../README.md).
