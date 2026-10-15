# PID in the focus-coil experiment 0

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

PID rendering script and simulation video of Experiment 0 (focus-coil prototype). See the scripts in the folder.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d_focus_coils.xml` | MuJoCo scene (XML) of the environment |
| `environment/mpi3d_focus_env.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `render_pid_focus.py` | Part of this experiment (see the script header). |

### Results

No result file was kept for this experiment; the outcome is described in `experiment_summary.pdf`.

### Simulation videos

- `videos/pid_focus_60_100mm.mp4`

Back to the [overview of this part](../README.md).
