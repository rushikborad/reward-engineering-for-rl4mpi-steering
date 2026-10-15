# PID against RL in the basic 3D coil-frame model

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The first comparison between PID and RL in 3D. `results/progress.csv` is the training log of the RL side; the simulation video shows the PID run.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_cage.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `pid_vs_rl_3d.py` | Training script used for the PID-against-RL comparison in the first 3D workspace. |
| `pid_vs_rl_3d_v2.py` | Second version of that script. |

### Results

Training logs (one row per update of the learning algorithm) and summary files:

- `results/progress.csv`

### Simulation videos

- `videos/pid_demo.mp4`

Back to the [overview of this part](../README.md).
