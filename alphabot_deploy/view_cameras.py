#!/usr/bin/env python3
"""
Real-time viewer for 3 RealSense cameras (front, wrist_left, wrist_right).

Displays camera feeds in a layout:
  Top:    front (head camera)
  Bottom: wrist_left | wrist_right

Usage:
    python alphabot_deploy/view_cameras.py \
        --camera-serials FRONT_SERIAL WRIST_LEFT_SERIAL WRIST_RIGHT_SERIAL

    # With custom resolution/fps:
    python alphabot_deploy/view_cameras.py \
        --camera-serials FRONT_SERIAL WRIST_LEFT_SERIAL WRIST_RIGHT_SERIAL \
        --width 1280 --height 720 --fps 15

Controls:
    q     - Quit
    s     - Save current frame to disk
    f     - Toggle FPS overlay
"""

import argparse
import logging
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def init_realsense_cameras(camera_serials: list[str], width=640, height=480, fps=30):
    """Initialize RealSense cameras by serial number."""
    ctx = rs.context()
    devices = list(ctx.query_devices())
    pipelines = []

    for serial in camera_serials:
        found = False
        for device in devices:
            if device.get_info(rs.camera_info.serial_number) == serial:
                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_device(serial)
                config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
                pipeline.start(config)
                pipelines.append(pipeline)
                logging.info(f"Camera {serial} connected")
                found = True
                break

        if not found:
            raise RuntimeError(f"Camera with serial {serial} not found")

    # Warm up
    time.sleep(1.0)
    for _ in range(30):
        for p in pipelines:
            p.wait_for_frames()

    logging.info(f"All {len(pipelines)} cameras initialized")
    return pipelines


def get_camera_frames(pipelines):
    """Capture frames from all cameras. Returns list of BGR images."""
    images = []
    for pipeline in pipelines:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None
        images.append(np.asanyarray(color_frame.get_data()))
    return images


def build_display(front_bgr, wrist_left_bgr, wrist_right_bgr, show_fps, fps_val):
    """Arrange 3 camera views into a single display image."""
    top_row = front_bgr
    bottom_row = np.hstack([wrist_left_bgr, wrist_right_bgr])

    # Resize bottom row to match top row width
    target_width = top_row.shape[1]
    if bottom_row.shape[1] != target_width:
        scale = target_width / bottom_row.shape[1]
        bottom_row = cv2.resize(
            bottom_row,
            (target_width, int(bottom_row.shape[0] * scale)),
        )

    display = np.vstack([top_row, bottom_row])

    # Labels
    cv2.putText(display, "Front", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(display, "WristLeft", (10, top_row.shape[0] + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(display, "WristRight",
                (wrist_left_bgr.shape[1] + 10, top_row.shape[0] + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if show_fps:
        cv2.putText(display, f"FPS: {fps_val:.1f}", (display.shape[1] - 180, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    return display


def main():
    parser = argparse.ArgumentParser(
        description="Real-time viewer for 3 RealSense cameras",
    )
    parser.add_argument(
        "--camera-serials", type=str, nargs=3, required=True,
        help="Camera serial numbers [front wrist_left wrist_right]",
    )
    parser.add_argument("--width", type=int, default=640, help="Resolution width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Resolution height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate (default: 30)")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Init cameras
    pipelines = init_realsense_cameras(args.camera_serials, args.width, args.height, args.fps)

    cv2.namedWindow("Camera View", cv2.WINDOW_NORMAL)
    logging.info("Press 'q' to quit, 's' to save frame, 'f' to toggle FPS")

    show_fps = True
    fps_val = 0.0
    frame_count = 0
    fps_timer = time.time()

    try:
        while True:
            t_start = time.time()

            images = get_camera_frames(pipelines)
            if images is None:
                logging.warning("Failed to capture frames, retrying...")
                continue

            display = build_display(images[0], images[1], images[2], show_fps, fps_val)
            cv2.imshow("Camera View", display)

            # FPS calculation
            frame_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps_val = frame_count / elapsed
                frame_count = 0
                fps_timer = time.time()

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                fname = f"capture_{int(time.time())}.png"
                cv2.imwrite(fname, display)
                logging.info(f"Saved: {fname}")
            elif key == ord('f'):
                show_fps = not show_fps

    except KeyboardInterrupt:
        logging.info("Stopped by user")
    finally:
        for p in pipelines:
            p.stop()
        cv2.destroyAllWindows()
        logging.info("Cameras stopped")


if __name__ == "__main__":
    main()
