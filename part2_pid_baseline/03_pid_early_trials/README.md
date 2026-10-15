# Early PID trials

Before the PID controller was run in the final environment, it was tried in several earlier settings of the exploration: in the first 3D workspace, with coil-current control, with the commanded point, and in the focus-coil prototypes. Each trial has its own folder with its code, `results/` and `videos/` where they exist, and a README listing each file. Every trial has its own `environment/` folder with the environment it ran in, and an `experiment_summary.pdf`.

| Folder | What it is |
|---|---|
| [`pid_coil_current_control/`](pid_coil_current_control/README.md) | PID with coil-current control |
| [`pid_coil_frame_3d_basic_model/`](pid_coil_frame_3d_basic_model/README.md) | PID in the basic 3D coil-frame model |
| [`pid_mpi_textbook_field_model/`](pid_mpi_textbook_field_model/README.md) | PID in the MPI textbook field model |
| [`pid_mpi_textbook_field_model_bugfix/`](pid_mpi_textbook_field_model_bugfix/README.md) | PID in the bug-fixed MPI textbook field model |
| [`pid_focus_coil_experiment0/`](pid_focus_coil_experiment0/README.md) | PID in the focus-coil experiment 0 |
| [`pid_coil_frame_3d_sac_200k_run/`](pid_coil_frame_3d_sac_200k_run/README.md) | PID in the 3D coil-frame model of the 200,000-step SAC run |
| [`pid_vs_rl_commanded_point/`](pid_vs_rl_commanded_point/README.md) | PID against RL with the commanded point |
| [`pid_vs_rl_coil_frame_3d_basic_model/`](pid_vs_rl_coil_frame_3d_basic_model/README.md) | PID against RL in the basic 3D coil-frame model |

Back to [Part II](../README.md).
