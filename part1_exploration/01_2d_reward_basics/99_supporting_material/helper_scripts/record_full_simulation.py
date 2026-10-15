"""
record_full_simulation.py
=========================
Records the ENTIRE 100K-step trained policy as one MP4 video.

What this does:
  - Runs the trained PPO policy episode by episode until
    the total step count reaches 100,000
  - Renders every step offscreen using MuJoCo's renderer
  - Writes frames to an MP4 file at 3x real speed
  - Overlays step count, episode number, distance, and result on every frame

No display / viewer window needed — works fully headless.

Usage:
    pip install opencv-python
    python record_full_simulation.py

Output:
    full_simulation.mp4  (~35-45 MB, ~2-3 minutes at 3x speed)

Estimated render time: 2-3 hours on a typical laptop
"""

import os
import sys
import time

# ── Check opencv is installed ─────────────────────────────────────────
try:
    import cv2
except ImportError:
    print("ERROR: opencv-python is not installed.")
    print("Fix:   pip install opencv-python")
    sys.exit(1)

import numpy as np

# ── Load the environment and model ────────────────────────────────────
# This imports everything from the main script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppo_mpi_scanner import MPIScannerEnv
import mujoco
from stable_baselines3 import PPO

# ══════════════════════════════════════════════════════════════════════
# SETTINGS — adjust these if needed
# ══════════════════════════════════════════════════════════════════════
MODEL_PATH   = "ppo_mpi_scanner.zip"   # your trained dense reward model
OUTPUT_PATH  = "full_simulation.mp4"   # output filename
TOTAL_STEPS  = 100_000                 # match your training run exactly
MAX_STEPS_EP = 500                     # episode step limit (same as training)
FRAME_SKIP   = 2                       # same as training
DRIVE_MAX    = 240.0                   # same as training

# Video settings
VIDEO_WIDTH  = 640
VIDEO_HEIGHT = 480
SPEED_MULT   = 3                       # 3x real speed — keeps video ~2 min
                                        # change to 1 for real-time (6-7 min)
                                        # change to 6 for fast overview (1 min)
VIDEO_FPS    = 30

# Camera settings — top-down view of the arena
CAM_DISTANCE  = 0.85
CAM_AZIMUTH   = 180
CAM_ELEVATION = -55
CAM_LOOKAT    = [0.14, 0.14, 0.05]    # look toward the target corner

# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════

# At 3x speed: we write 1 frame to video for every SPEED_MULT steps
# So at 3x: every 3rd step gets a frame → video fps stays at 30

def add_overlay(frame, step_total, episode_num, ep_step,
                dist, success, failed, successes, total_eps):
    """Draw text overlays on the frame."""
    h, w = frame.shape[:2]

    # Top-left: episode and step info
    cv2.putText(frame, f"Episode {episode_num}",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
    cv2.putText(frame, f"Step (this ep): {ep_step}  |  Total: {step_total:,}",
        (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    # Distance bar
    cv2.putText(frame, f"Dist to target: {dist:.4f} m  (goal < 0.02 m)",
        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    # Progress bar — total steps
    bar_x, bar_y, bar_w, bar_h = 10, 92, w-20, 10
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (60,60,60), -1)
    fill = int(bar_w * (step_total / TOTAL_STEPS))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+fill, bar_y+bar_h), (50,200,100), -1)
    pct = step_total / TOTAL_STEPS * 100
    cv2.putText(frame, f"{pct:.1f}% complete",
        (bar_x+bar_w//2 - 45, bar_y+bar_h+16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    # Top-right: success rate
    rate = successes / total_eps * 100 if total_eps > 0 else 0.0
    cv2.putText(frame, f"Success: {successes}/{total_eps} = {rate:.1f}%",
        (w-260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255,255,255), 2)

    # Episode result (shown only when terminated/truncated)
    if success:
        label, col = "SUCCESS", (0, 255, 0)
    elif failed:
        label, col = "FAILED", (0, 80, 255)
    else:
        label, col = "Running...", (0, 200, 255)
    cv2.putText(frame, label,
        (w-190, h-18), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)

    return frame


# ══════════════════════════════════════════════════════════════════════
# MAIN RECORDING LOOP
# ══════════════════════════════════════════════════════════════════════
def main():
    print("=" * 65)
    print("Full Simulation Recorder — 100K steps")
    print(f"  Model:   {MODEL_PATH}")
    print(f"  Output:  {OUTPUT_PATH}")
    print(f"  Steps:   {TOTAL_STEPS:,}")
    print(f"  Speed:   {SPEED_MULT}x real-time")
    print(f"  Est. video duration: ~{TOTAL_STEPS*FRAME_SKIP*0.002/SPEED_MULT/60:.1f} min")
    print(f"  Est. render time:    ~2-3 hours on laptop")
    print("=" * 65)

    # ── Load model ────────────────────────────────────────────────────
    print("Loading model...", flush=True)
    model = PPO.load(MODEL_PATH)

    # ── Create headless environment ───────────────────────────────────
    env = MPIScannerEnv(
        render_mode="none",
        frame_skip=FRAME_SKIP,
        max_steps=MAX_STEPS_EP,
        drive_current_max=DRIVE_MAX,
    )

    # ── Set up MuJoCo offscreen renderer ─────────────────────────────
    renderer = mujoco.Renderer(env.model, height=VIDEO_HEIGHT, width=VIDEO_WIDTH)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type      = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance  = CAM_DISTANCE
    camera.azimuth   = CAM_AZIMUTH
    camera.elevation = CAM_ELEVATION
    camera.lookat[0] = CAM_LOOKAT[0]
    camera.lookat[1] = CAM_LOOKAT[1]
    camera.lookat[2] = CAM_LOOKAT[2]

    def grab_frame():
        renderer.update_scene(env.data, camera=camera)
        rgb = renderer.render()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # ── Set up video writer ───────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, VIDEO_FPS,
                             (VIDEO_WIDTH, VIDEO_HEIGHT))
    if not writer.isOpened():
        print(f"ERROR: Cannot open video writer for {OUTPUT_PATH}")
        env.close()
        return

    # ── Recording loop ────────────────────────────────────────────────
    total_steps  = 0
    total_frames = 0
    total_eps    = 0
    successes    = 0
    t_start      = time.perf_counter()

    print("Recording started...", flush=True)
    print("Progress updates every 5,000 steps.\n", flush=True)

    while total_steps < TOTAL_STEPS:

        # ── New episode ───────────────────────────────────────────────
        obs, _ = env.reset()
        total_eps += 1
        ep_step = 0
        ep_success = False
        ep_failed  = False

        # Write spawn frame
        frame = grab_frame()
        frame = add_overlay(frame, total_steps, total_eps, 0,
                            0.0, False, False, successes, total_eps)
        writer.write(frame)
        total_frames += 1

        # ── Episode loop ──────────────────────────────────────────────
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_steps += 1
            ep_step     += 1

            dist    = info.get("dist", 0.0) or 0.0
            success = info.get("success", False)
            oob     = info.get("out_of_bounds", False)

            # Write frame every SPEED_MULT steps
            if total_steps % SPEED_MULT == 0:
                done_now = terminated or truncated
                frame = grab_frame()
                frame = add_overlay(frame, total_steps, total_eps,
                                    ep_step, dist, success,
                                    (truncated and not success) or oob,
                                    successes, total_eps)
                writer.write(frame)
                total_frames += 1

            # Progress print every 5000 steps
            if total_steps % 5000 == 0:
                elapsed = time.perf_counter() - t_start
                eta_s = elapsed / total_steps * (TOTAL_STEPS - total_steps)
                rate = successes / total_eps * 100 if total_eps > 0 else 0
                print(f"  steps={total_steps:,}  episodes={total_eps}"
                      f"  success_rate={rate:.1f}%"
                      f"  elapsed={elapsed/60:.1f}min"
                      f"  ETA={eta_s/60:.0f}min",
                      flush=True)

            # Episode end
            if terminated or truncated:
                if success:
                    successes += 1
                    ep_success = True
                else:
                    ep_failed = True

                # Freeze final frame for 1 second so result is visible
                freeze_frames = VIDEO_FPS  # 1 second
                frame = grab_frame()
                frame = add_overlay(frame, total_steps, total_eps,
                                    ep_step, dist, ep_success, ep_failed,
                                    successes, total_eps)
                for _ in range(freeze_frames):
                    writer.write(frame)
                    total_frames += 1

                break

            # Stop if we've hit total_steps limit mid-episode
            if total_steps >= TOTAL_STEPS:
                break

    # ── Finish ────────────────────────────────────────────────────────
    writer.release()
    renderer.close()
    env.close()

    elapsed = time.perf_counter() - t_start
    file_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    rate = successes / total_eps * 100 if total_eps > 0 else 0

    print("\n" + "=" * 65)
    print("RECORDING COMPLETE")
    print(f"  Output file   : {OUTPUT_PATH}")
    print(f"  File size     : {file_mb:.1f} MB")
    print(f"  Total frames  : {total_frames:,}")
    print(f"  Video duration: {total_frames/VIDEO_FPS/60:.1f} min")
    print(f"  Total steps   : {total_steps:,}")
    print(f"  Total episodes: {total_eps}")
    print(f"  Final success : {successes}/{total_eps} = {rate:.1f}%")
    print(f"  Render time   : {elapsed/60:.0f} min")
    print("=" * 65)


if __name__ == "__main__":
    main()