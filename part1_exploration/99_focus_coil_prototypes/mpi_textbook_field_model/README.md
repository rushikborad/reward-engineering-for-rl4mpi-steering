# MPI textbook field model (linear field near the field-free point)

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

A model built from the formulas of the MPI textbook (Knopp & Buzug), where the field near the field-free point is linear.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_new.xml` | MuJoCo scene (XML) of the environment |
| `environment/mpi3d_book_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `mpi3d_book_train.py` | Training script for the textbook-physics environment. |
| `render_my_model.py` | Renders a simulation video of a trained model at its true positions. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/sac_book_100k_progress.csv`
- `results/sac_book_first_attempt_progress.csv`

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

- `videos/my_run.mp4`
- `videos/rl_far_10.mp4`

Back to the [overview of this part](../README.md).
