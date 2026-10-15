@echo off
REM Experiment 10 (RQ2): 8 settings x 5 seeds, PPO, 100K steps, FOUR windows. About 16-25 minutes with 4+ free CPU cores.
cd /d "%~dp0"
py check_setup10.py
if errorlevel 1 goto fail
start "exp10 A" cmd /k "py train_experiment10.py --cases task --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_task --models-dir experiment10_models_task --tensorboard-dir experiment10_tb_task --checkpoints-dir experiment10_ckpt_task && py train_experiment10.py --cases control --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_control --models-dir experiment10_models_control --tensorboard-dir experiment10_tb_control --checkpoints-dir experiment10_ckpt_control"
start "exp10 B" cmd /k "py train_experiment10.py --cases smooth --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_smooth --models-dir experiment10_models_smooth --tensorboard-dir experiment10_tb_smooth --checkpoints-dir experiment10_ckpt_smooth && py train_experiment10.py --cases fov --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_fov --models-dir experiment10_models_fov --tensorboard-dir experiment10_tb_fov --checkpoints-dir experiment10_ckpt_fov"
start "exp10 C" cmd /k "py train_experiment10.py --cases all --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_all --models-dir experiment10_models_all --tensorboard-dir experiment10_tb_all --checkpoints-dir experiment10_ckpt_all && py train_experiment10.py --cases control --suffix _strong --control-weight 0.2 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_control_strong --models-dir experiment10_models_control_strong --tensorboard-dir experiment10_tb_control_strong --checkpoints-dir experiment10_ckpt_control_strong"
start "exp10 D" cmd /k "py train_experiment10.py --cases smooth --suffix _strong --smooth-weight 0.1 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_smooth_strong --models-dir experiment10_models_smooth_strong --tensorboard-dir experiment10_tb_smooth_strong --checkpoints-dir experiment10_ckpt_smooth_strong && py train_experiment10.py --cases fov --suffix _strong --fov-weight 10 --algorithm ppo --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment10_results_fov_strong --models-dir experiment10_models_fov_strong --tensorboard-dir experiment10_tb_fov_strong --checkpoints-dir experiment10_ckpt_fov_strong"
echo Four windows started. When all say "All runs complete", run:  py merge_experiment10.py
pause
exit /b 0
:fail
echo Setup check failed - fix the message above first.
pause
exit /b 1
