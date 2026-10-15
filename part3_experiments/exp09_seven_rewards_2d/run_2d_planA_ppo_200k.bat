@echo off
REM Experiment 9 (2D focus-coil), PLAN A: PPO, all 7 rewards, 5 seeds, 200K steps, one window. About 4 hours.
cd /d "%~dp0"
py check_setup9.py
if errorlevel 1 goto fail
py ..\..\part2_pid_baseline\05_pid_final_environment_2d\pid_experiment9.py --episodes 100
py train_experiment9.py --algorithms ppo --seeds 0 1 2 3 4 --steps 200000 --eval-episodes 100 --results-dir experiment9_results_ppo --models-dir experiment9_models_ppo --tensorboard-dir experiment9_tb_ppo --checkpoints-dir experiment9_ckpt_ppo
py merge_experiment9.py
echo.
echo DONE. Merged results are in experiment9_results_merged.
pause
exit /b 0
:fail
echo Setup check failed - fix the message above first.
pause
exit /b 1
