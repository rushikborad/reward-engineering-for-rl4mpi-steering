# run_pending_gpu.ps1
# Pending training runs for Chapter 5. Run from the folder that contains
#   train_experiment8_gpu.py, experiment8_env.py, mpi3d_focus_env.py, easy_3d_focus_coils.xml
# Every batch writes to its OWN folders, so file names such as ppo_sparse_seed0_learning_curve.csv
# can no longer overwrite each other (this was the cause of the missing curves).
# If a run is interrupted, run the same command again: --resume skips finished runs.

# 0. Check the GPU and do a 2-minute smoke test (must print "cuda available: True")
py train_experiment8_gpu.py --algorithms sac ppo --rewards waypoint --seeds 0 --steps 10000 `
   --eval-episodes 20 --device cuda --results-dir smoke_results --models-dir smoke_models `
   --tensorboard-dir smoke_tb --checkpoints-dir smoke_ckpt

# 1. BATCH A (3D, main target): PPO, all seven rewards, 200 000 steps, 5 seeds = 35 runs.
#    Gives the per-seed learning curves that are missing for PPO. It is a NEW batch
#    (a third one), so its numbers will differ from experiment9; see the note in the reply.
#    PPO with small MLPs is often as fast on the CPU as on the GPU; if the smoke test is slow
#    with --device cuda, repeat it with --device cpu and use whichever is faster.
py train_experiment8_gpu.py --algorithms ppo `
   --rewards sparse dense pbrs waypoint shell well rings `
   --seeds 0 1 2 3 4 --steps 200000 --eval-episodes 100 --eval-freq 25000 --device cuda `
   --results-dir batchA_ppo3d_results --models-dir batchA_ppo3d_models `
   --tensorboard-dir batchA_ppo3d_tb --checkpoints-dir batchA_ppo3d_ckpt --resume

# 2. BATCH B (optional, 3D, reachable target (-2,-3,10) cm): SAC, all seven rewards, 100 000 steps.
#    Closes the open point "reachable-target test used PPO only". The hold-test script is needed
#    afterwards to measure the hold distance from the saved models.
py train_experiment8_gpu.py --algorithms sac `
   --rewards sparse dense pbrs waypoint shell well rings `
   --seeds 0 1 2 3 4 --steps 100000 --eval-episodes 100 --eval-freq 25000 --device cuda `
   --target-cm -2 -3 10 `
   --results-dir batchB_sac_reachable_results --models-dir batchB_sac_reachable_models `
   --tensorboard-dir batchB_sac_reachable_tb --checkpoints-dir batchB_sac_reachable_ckpt --resume

# 3. Pack ONLY the result folders (CSV and config files; no models) for upload to the chat
Compress-Archive -Path batchA_ppo3d_results -DestinationPath batchA_ppo3d_results.zip -Force
Compress-Archive -Path batchB_sac_reachable_results -DestinationPath batchB_sac_reachable_results.zip -Force
# Also upload the TensorBoard folders if the zip of the results is missing a learning_curve.csv.
