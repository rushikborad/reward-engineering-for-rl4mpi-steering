@echo off
REM Experiment 9 (2D focus-coil), PLAN B (shorter): SAC, all 7 rewards, 5 seeds, 100K steps, FOUR windows. About 5 hours with 8+ CPU cores.
REM Choose EITHER this file OR run_2d_planB_sac_200k_7windows.bat, not both.
cd /d "%~dp0"
py check_setup9.py
if errorlevel 1 goto fail
start "exp9 SAC g1" cmd /k py train_experiment9.py --algorithms sac --rewards sparse dense --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment9_results_sac100_g1 --models-dir experiment9_models_sac100_g1 --tensorboard-dir experiment9_tb_sac100_g1 --checkpoints-dir experiment9_ckpt_sac100_g1
start "exp9 SAC g2" cmd /k py train_experiment9.py --algorithms sac --rewards pbrs waypoint --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment9_results_sac100_g2 --models-dir experiment9_models_sac100_g2 --tensorboard-dir experiment9_tb_sac100_g2 --checkpoints-dir experiment9_ckpt_sac100_g2
start "exp9 SAC g3" cmd /k py train_experiment9.py --algorithms sac --rewards shell well --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment9_results_sac100_g3 --models-dir experiment9_models_sac100_g3 --tensorboard-dir experiment9_tb_sac100_g3 --checkpoints-dir experiment9_ckpt_sac100_g3
start "exp9 SAC g4" cmd /k py train_experiment9.py --algorithms sac --rewards rings --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --results-dir experiment9_results_sac100_g4 --models-dir experiment9_models_sac100_g4 --tensorboard-dir experiment9_tb_sac100_g4 --checkpoints-dir experiment9_ckpt_sac100_g4
echo Four windows started. When each prints "All runs complete", run:  py merge_experiment9.py   then zip experiment9_results_merged.
pause
exit /b 0
:fail
echo Setup check failed - fix the message above first.
pause
exit /b 1
