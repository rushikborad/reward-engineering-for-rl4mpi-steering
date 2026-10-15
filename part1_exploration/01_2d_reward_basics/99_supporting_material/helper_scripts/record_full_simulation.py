import os
import sys
import time

try:
    import cv2
except ImportError:
    print("ERROR: opencv-python is not installed.")
    print("Fix:   pip install opencv-python")
    sys.exit(1)

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppo_mpi_scanner import MPIScannerEnv
import mujoco
from stable_baselines3 import PPO

MODEL_PATH   = "ppo_mpi_scanner.zip"
OUTPUT_PATH  = "full_simulation.mp4"
TOTAL_STEPS  = 100_000
MAX_STEPS_EP = 500
FRAME_SKIP   = 2
DRIVE_MAX    = 240.0

VIDEO_WIDTH  = 640
VIDEO_HEIGHT = 480
SPEED_MULT   = 3
VIDEO_FPS    = 30

CAM_DISTANCE  = 0.85
CAM_AZIMUTH   = 180
CAM_ELEVATION = -55
CAM_LOOKAT    = [0.14, 0.14, 0.05]


def add_overlay(frame, step_total, episode_num, ep_step,
                dist, success, failed, successes, total_eps):
    h, w = frame.shape[:2]

    cv2.putText(frame, f"Episode {episode_num}",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
    cv2.putText(frame, f"Step (this ep): {ep_step}  |  Total: {step_total:,}",
        (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    cv2.putText(frame, f"Dist to target: {dist:.4f} m  (goal < 0.02 m)",
        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    bar_x, bar_y, bar_w, bar_h = 10, 92, w-20, 10
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (60,60,60), -1)
    fill = int(bar_w * (step_total / TOTAL_STEPS))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+fill, bar_y+bar_h), (50,200,100), -1)
    pct = step_total / TOTAL_STEPS * 100
    cv2.putText(frame, f"{pct:.1f}% complete",
        (bar_x+bar_w//2 - 45, bar_y+bar_h+16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    rate = successes / total_eps * 100 if total_eps > 0 else 0.0
    cv2.putText(frame, f"Success: {successes}/{total_eps} = {rate:.1f}%",
        (w-260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255,255,255), 2)

    if success:
        label, col = "SUCCESS", (0, 255, 0)
    elif failed:
        label, col = "FAILED", (0, 80, 255)
    else:
        label, col = "Running...", (0, 200, 255)
    cv2.putText(frame, label,
        (w-190, h-18), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)

    return frame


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

    print("Loading model...", flush=True)
    model = PPO.load(MODEL_PATH)

    env = MPIScannerEnv(
        render_mode="none",
        frame_skip=FRAME_SKIP,
        max_steps=MAX_STEPS_EP,
        drive_current_max=DRIVE_MAX,
    )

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

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, VIDEO_FPS,
                             (VIDEO_WIDTH, VIDEO_HEIGHT))
    if not writer.isOpened():
        print(f"ERROR: Cannot open video writer for {OUTPUT_PATH}")
        env.close()
        return

    total_steps  = 0
    total_frames = 0
    total_eps    = 0
    successes    = 0
    t_start      = time.perf_counter()

    print("Recording started...", flush=True)
    print("Progress updates every 5,000 steps.\n", flush=True)

    while total_steps < TOTAL_STEPS:
        obs, _ = env.reset()
        total_eps += 1
        ep_step = 0
        ep_success = False
        ep_failed  = False

        frame = grab_frame()
        frame = add_overlay(frame, total_steps, total_eps, 0,
                            0.0, False, False, successes, total_eps)
        writer.write(frame)
        total_frames += 1

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_steps += 1
            ep_step     += 1

            dist    = info.get("dist", 0.0) or 0.0
            success = info.get("success", False)
            oob     = info.get("out_of_bounds", False)

            if total_steps % SPEED_MULT == 0:
                done_now = terminated or truncated
                frame = grab_frame()
                frame = add_overlay(frame, total_steps, total_eps,
                                    ep_step, dist, success,
                                    (truncated and not success) or oob,
                                    successes, total_eps)
                writer.write(frame)
                total_frames += 1

            if total_steps % 5000 == 0:
                elapsed = time.perf_counter() - t_start
                eta_s = elapsed / total_steps * (TOTAL_STEPS - total_steps)
                rate = successes / total_eps * 100 if total_eps > 0 else 0
                print(f"  steps={total_steps:,}  episodes={total_eps}"
                      f"  success_rate={rate:.1f}%"
                      f"  elapsed={elapsed/60:.1f}min"
                      f"  ETA={eta_s/60:.0f}min",
                      flush=True)

            if terminated or truncated:
                if success:
                    successes += 1
                    ep_success = True
                else:
                    ep_failed = True

                freeze_frames = VIDEO_FPS
                frame = grab_frame()
                frame = add_overlay(frame, total_steps, total_eps,
                                    ep_step, dist, ep_success, ep_failed,
                                    successes, total_eps)
                for _ in range(freeze_frames):
                    writer.write(frame)
                    total_frames += 1

                break

            if total_steps >= TOTAL_STEPS:
                break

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
