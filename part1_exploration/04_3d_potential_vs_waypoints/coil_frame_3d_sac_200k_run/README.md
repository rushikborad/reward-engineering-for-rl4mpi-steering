# 3D coil-frame model, SAC run of 200,000 steps

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The final script of this line of work (run 7, 200,000 steps) and two scripts that render simulation videos from its trained model.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `reach_3d_sac_run7_200k.py` | The 3D SAC script of run 7 (200,000 steps). |
| `render_far_7to3.py` | Records the trained model going from >= 7 cm to the target. |
| `render_video.py` | Records the 200k-step model at the target it was trained on. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/sac_200k_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

No simulation video was kept for this experiment.

Back to the [overview of this part](../README.md).
