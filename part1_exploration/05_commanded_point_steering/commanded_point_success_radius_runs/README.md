# Commanded-point steering: training and videos for different success radii

**One-file summary:** [`experiment_summary.pdf`](experiment_summary.pdf) explains purpose, method, environment, parameters, results and findings of this folder, so that you can read it without opening the other files.

The first RL training and recording scripts for the commanded-point idea. The simulation videos show success radii of 0.5, 1 and 2 cm.

### Environment used here

The environment this experiment runs in is in the `environment/` folder:

| File | What it is |
|---|---|
| `environment/easy_3d.xml` | 3D MuJoCo model: workspace, coils, particle that can move in x, y and z. |

Every experiment folder carries its own copy of the environment it runs in, so that you can see at a glance which environment was used. Identical copies therefore exist in several folders by design; if an environment file is edited, the copies must be edited too. The scripts find `environment/` next to themselves, so they are run from this folder.

### Code

| File | What it is |
|---|---|
| `record_rl.py` | Records the trained agent (learned policy only, no waypoints). |
| `rl_render_video.py` | Renders the trained agent to a video. |
| `rl_train_mpi.py` | First RL training script with the potential-based dense reward. |
| `train_rl.py` | First RL training script (second copy with a different setup). |

### Results

No result file was kept for this experiment; the outcome is described in `experiment_summary.pdf`.

Some logs were recovered from the TensorBoard files of the original runs and converted to CSV (`step` column = training step).

### Simulation videos

- `videos/rl_0p5cm.mp4`
- `videos/rl_1cm.mp4`
- `videos/rl_2cm.mp4`
- `videos/rl_agent.mp4`

Back to the [overview of this part](../README.md).
