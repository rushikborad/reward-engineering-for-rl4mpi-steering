# Basic three-dimensional (3D) coil-frame model

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The first 3D model: a box-shaped frame of coils (the 'cage') around the workspace, with the 3D script that goes with it.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_cage.xml` | 3D model with the frame of coils (the 'cage') around the workspace. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `cage_3d.py` | First 3D version: the particle moves in space inside a frame of coils (the 'cage'). |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

- `videos/demo_3d.mp4`

Back to the [overview of this part](../README.md).
