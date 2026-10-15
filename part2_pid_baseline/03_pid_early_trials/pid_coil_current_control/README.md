# PID with coil-current control

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

PID for the environment where the agent sets the coil currents. The relation between currents and force is non-linear and coupled, so the PID output has to be scaled and clipped.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | MuJoCo scene (XML) of the environment |
| `environment/fullphys.py` | environment module (Python) |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `pid_fullphys.py` | PID for the coil-current environment (agent sets the coil currents); it imports `fullphys` from `environment/`. |

### Results

No result file was kept for this experiment; the outcome is described in `experiment_summary.pdf`.

### Simulation videos

No simulation video was kept for this experiment.

### Good to know

`pid_fullphys.py` imports the coil-current environment as the module `fullphys`; a copy is in `environment/fullphys.py` together with the scene `easy_3d.xml`.

Back to the [overview of this part](../README.md).
