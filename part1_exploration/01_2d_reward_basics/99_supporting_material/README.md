# Supporting material of step 1 (not experiments)

This folder is named with 99 so that it is listed last. It holds what was needed to get the first experiments going, but it is not an experiment of its own, and you can skip it when you read the repository step by step.

- `early_environment_and_training_scripts/` - the very first environment class and the first PPO/SAC scripts, written before P1.
- `xml_models/` - the first XML scene files (the scene used by P1 is in `p1_dense_reward_2d/environment/`).
- `helper_scripts/` - small one-off tools (patching scripts, early simulations, a recording script).
- `older_ppo_versions/` - six older working copies of the PPO script, kept so that no version is lost. Their order is not known, so they are only numbered.

## Files per sub-folder

**`early_environment_and_training_scripts/`**

| File | What it is |
|---|---|
| `easy.py` | The first 2D environment class. |
| `interchangble_ppo_sac.py` | First script in which PPO and SAC can be exchanged. |
| `sac_mpi_scanner.py` | First SAC training script. |

**`xml_models/`**

| File | What it is |
|---|---|
| `easy_SAC.xml` | Early 2D model for SAC. |
| `easy_setup.xml` | Early 2D model used by the first scripts. |
| `easy_setup_video.xml` | Model with a camera setup for videos. |
| `magnetic_corridor.xml` | Model of a magnetic corridor (very first test). |
| `mpi_ffl.xml` | Model with a field-free line (very first test). |

**`helper_scripts/`**

| File | What it is |
|---|---|
| `README.md` | Older working copy of the PPO scanner script. |
| `check_close.py` | Checks the `close()` method of the PPO script. |
| `fix_ppo.py` | One-off script that patched the PPO script. |
| `fix_xml.py` | One-off script that repaired the XML file. |
| `magnetic_sphere_sim.py` | Very first simulation of a magnetic sphere (PyBullet). |
| `magnetic_sphere_sim_updated.py` | Updated version of that simulation. |
| `monitor_training.ps1` | PowerShell script to watch the training log. |
| `record_full_simulation.py` | Records a full simulation to video. |
| `run_magnetic_sphere.py` | Runs the magnetic-corridor model. |
| `run_mpi_ffl.py` | Runs the field-free-line model. |

**`older_ppo_versions/`**

| File | What it is |
|---|---|
| `ppo_scanner_copy_1.py` | Older working copy of the PPO scanner script. |
| `ppo_scanner_copy_2_with_video.py` | Older working copy of the PPO scanner script. |
| `ppo_scanner_copy_3.py` | Older working copy of the PPO scanner script. |
| `ppo_scanner_copy_4.py` | Older working copy of the PPO scanner script. |
| `ppo_scanner_copy_5.py` | Older working copy of the PPO scanner script. |
| `ppo_scanner_copy_6.py` | Older working copy of the PPO scanner script. |

Back to the [overview of step 1](../README.md).
