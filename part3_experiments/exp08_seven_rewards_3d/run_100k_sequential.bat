@echo off
REM Experiment 8, 100K steps, one window, everything in sequence (about 11-12 hours). Double-click or run from PowerShell.
cd /d "%~dp0"
py check_setup.py
if errorlevel 1 goto fail
py ..\..\part2_pid_baseline\04_pid_final_environment_3d\pid_experiment8.py --episodes 100
py train_experiment8.py --algorithms ppo --rewards waypoint shell well rings --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment8_results_ppo --models-dir experiment8_models_ppo --tensorboard-dir experiment8_tb_ppo --checkpoints-dir experiment8_ckpt_ppo
py train_experiment8.py --algorithms sac --rewards waypoint shell well rings --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment8_results_sac --models-dir experiment8_models_sac --tensorboard-dir experiment8_tb_sac --checkpoints-dir experiment8_ckpt_sac
py merge_experiment8.py
echo.
echo DONE. Merged results are in experiment8_results_merged.
pause
exit /b 0
:fail
echo Setup check failed - fix the message above first.
pause
exit /b 1
