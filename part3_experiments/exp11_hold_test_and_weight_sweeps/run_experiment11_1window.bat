@echo off
REM Experiment 11 in ONE window (about 2 hours).
cd /d "%~dp0"
py check_setup11.py
if errorlevel 1 goto fail
py train_experiment11.py --cases control --control-weight 0.05 --suffix _w0.05 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --eval-freq 100000 --checkpoint-freq 100000 --results-dir experiment11_results_B_w0.05 --models-dir experiment11_models_B_w0.05 --tensorboard-dir experiment11_tb_B_w0.05 --checkpoints-dir experiment11_ckpt_B_w0.05
py train_experiment11.py --cases task --suffix _early --target-cm -2 -5 10 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 50 --eval-freq 10000 --checkpoint-freq 100000 --results-dir experiment11_results_C_task --models-dir experiment11_models_C_task --tensorboard-dir experiment11_tb_C_task --checkpoints-dir experiment11_ckpt_C_task
py train_experiment11.py --cases control --control-weight 0.1 --suffix _w0.1 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --eval-freq 100000 --checkpoint-freq 100000 --results-dir experiment11_results_B_w0.1 --models-dir experiment11_models_B_w0.1 --tensorboard-dir experiment11_tb_B_w0.1 --checkpoints-dir experiment11_ckpt_B_w0.1
py train_experiment11.py --cases control --suffix _early --target-cm -2 -5 10 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 50 --eval-freq 10000 --checkpoint-freq 100000 --results-dir experiment11_results_C_control --models-dir experiment11_models_C_control --tensorboard-dir experiment11_tb_C_control --checkpoints-dir experiment11_ckpt_C_control
py train_experiment11.py --cases control --control-weight 0.5 --suffix _w0.5 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --eval-freq 100000 --checkpoint-freq 100000 --results-dir experiment11_results_B_w0.5 --models-dir experiment11_models_B_w0.5 --tensorboard-dir experiment11_tb_B_w0.5 --checkpoints-dir experiment11_ckpt_B_w0.5
py train_experiment11.py --cases smooth --suffix _early --target-cm -2 -5 10 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 50 --eval-freq 10000 --checkpoint-freq 100000 --results-dir experiment11_results_C_smooth --models-dir experiment11_models_C_smooth --tensorboard-dir experiment11_tb_C_smooth --checkpoints-dir experiment11_ckpt_C_smooth
py train_experiment11.py --cases control --control-weight 1.0 --suffix _w1.0 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --eval-freq 100000 --checkpoint-freq 100000 --results-dir experiment11_results_B_w1.0 --models-dir experiment11_models_B_w1.0 --tensorboard-dir experiment11_tb_B_w1.0 --checkpoints-dir experiment11_ckpt_B_w1.0
py train_experiment11.py --cases smooth --smooth-weight 0.1 --suffix _early_strong --target-cm -2 -5 10 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 50 --eval-freq 10000 --checkpoint-freq 100000 --results-dir experiment11_results_C_smooth_strong --models-dir experiment11_models_C_smooth_strong --tensorboard-dir experiment11_tb_C_smooth_strong --checkpoints-dir experiment11_ckpt_C_smooth_strong
py merge_experiment11.py
echo DONE. Merged results are in experiment11_results_merged.
pause
exit /b 0
:fail
echo Setup check failed.
pause
exit /b 1
