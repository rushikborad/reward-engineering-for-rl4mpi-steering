# MPI textbook field model, bug-fixed version

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The same model after a bug fix, with its own training and rendering scripts.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_fixed.xml` | MuJoCo scene (XML) of the environment |
| `environment/mpi3d_book_env_fixed.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `mpi3d_book_train_fixed.py` | Training script for the fixed environment. |
| `render_my_model.py` | Renders a simulation video of a trained model at its true positions. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/sac_book_fixed_200k_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

- `videos/far_60_to_100mm.mp4`
- `videos/far_distance.mp4`
- `videos/my_run.mp4`

Back to the [overview of this part](../README.md).
