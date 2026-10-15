@echo off
REM Experiment 8, 100K steps, FOUR windows in parallel (one per reward; about 3-6 hours, needs 8+ CPU cores).
REM When all four windows say they are finished, run:  py merge_experiment8.py   and upload experiment8_results_merged
cd /d "%~dp0"
py check_setup.py
if errorlevel 1 goto fail
py ..\..\part2_pid_baseline\04_pid_final_environment_3d\pid_experiment8.py --episodes 100
for %%R in (waypoint shell well rings) do start "exp8 %%R" cmd /k py train_experiment8.py --algorithms ppo sac --rewards %%R --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment8_results_%%R --models-dir experiment8_models_%%R --tensorboard-dir experiment8_tb_%%R --checkpoints-dir experiment8_ckpt_%%R
echo Four windows started. Wait until each one prints "All runs complete", then run: py merge_experiment8.py
pause
exit /b 0
:fail
echo Setup check failed - fix the message above first.
pause
exit /b 1
