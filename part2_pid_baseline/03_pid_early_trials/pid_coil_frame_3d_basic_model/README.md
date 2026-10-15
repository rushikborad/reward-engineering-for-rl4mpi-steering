# PID in the basic 3D coil-frame model

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The first PID controller in 3D, built on the first 3D workspace. The 13 simulation videos show single PID episodes (successes and time-outs) and the baseline for a target at negative z.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | MuJoCo scene (XML) of the environment |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `pid_reach_3d_coil_frame_basic_model.py` | PID version of the 3D reaching task, adapted from the first SAC script (it still carries that script's header). |

### Results

No result file was kept for this experiment; the outcome is described in `experiment_summary.pdf`.

### Simulation videos

- `videos/pid_baseline_negative_z_target.mp4`
- `videos/pid_run_ep001_success.mp4`
- `videos/pid_run_ep001_timeout.mp4`
- `videos/pid_run_ep002_success.mp4`
- `videos/pid_run_ep002_timeout.mp4`
- `videos/pid_run_ep003_success.mp4`
- `videos/pid_run_ep003_timeout.mp4`
- `videos/pid_run_ep004_success.mp4`
- `videos/pid_run_ep004_timeout.mp4`
- `videos/pid_run_ep005_success.mp4`
- `videos/pid_run_ep005_timeout.mp4`
- `videos/pid_run_ep006_success.mp4`
- `videos/pid_run_ep006_timeout.mp4`

Back to the [overview of this part](../README.md).
