@echo off
REM Experiment 9 (2D focus-coil), PLAN B: SAC, all 7 rewards, 5 seeds, 200K steps, SEVEN windows (one per reward).
REM About 5-6 hours if the PC has 14+ CPU cores (about 1 hour per seed in each window). On fewer cores it is slower.
REM Choose EITHER this file OR run_2d_planB_sac_100k_4windows.bat, not both.
cd /d "%~dp0"
py check_setup9.py
if errorlevel 1 goto fail
for %%R in (sparse dense pbrs waypoint shell well rings) do start "exp9 SAC %%R" cmd /k py train_experiment9.py --algorithms sac --rewards %%R --seeds 0 1 2 3 4 --steps 200000 --eval-episodes 100 --results-dir experiment9_results_sac_%%R --models-dir experiment9_models_sac_%%R --tensorboard-dir experiment9_tb_sac_%%R --checkpoints-dir experiment9_ckpt_sac_%%R
echo Seven windows started. When each prints "All runs complete", run:  py merge_experiment9.py   then zip experiment9_results_merged.
pause
exit /b 0
:fail
echo Setup check failed - fix the message above first.
pause
exit /b 1
