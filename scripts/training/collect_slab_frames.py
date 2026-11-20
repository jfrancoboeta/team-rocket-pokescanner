"""
PokéScanner — Collect Frames for Slab Detector Training

Captures stream frames when F4 is pressed. These frames will be
annotated to train a YOLO model that detects slab labels.

Usage:
  py scripts/training/collect_slab_frames.py
  py scripts/training/collect_slab_frames.py --monitor 1
  py scripts/training/collect_slab_frames.py --select-roi
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from datetime import datetime

import dxcam
import cv2
import numpy as np
from pynput import keyboard

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRAMES_DIR = PROJECT_ROOT / "data" / "slab_training" / "frames"
CONFIGS_DIR = PROJECT_ROOT / "configs"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)


def select_roi():
    import dxcam
    print("  Position your stream, press Enter...")
    input()

    camera = dxcam.create(output_color="BGR")
    screenshot = camera.grab()
    del camera

    if screenshot is None:
        print("  ✗ Failed to capture screen")
        return None

    display = (screenshot.astype(np.float32) * 0.5).astype(np.uint8)
    h, w = display.shape[:2]
    scale = min(1200 / w, 1200 / h, 1.0)
    if scale < 1.0:
        display = cv2.resize(display, (int(w * scale), int(h * scale)))

    cv2.putText(display, "Draw rectangle over STREAM area. ENTER=confirm",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    roi = cv2.selectROI("Select Stream Region", display, showCrosshair=True)
    cv2.destroyAllWindows()

    if roi[2] == 0 or roi[3] == 0:
        print("  Cancelled.")
        return None

    x, y, rw, rh = roi
    if scale < 1.0:
        x, y, rw, rh = int(x/scale), int(y/scale), int(rw/scale), int(rh/scale)

    return (x, y, x + rw, y + rh)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--monitor", type=int, default=0)
    parser.add_argument("--select-roi", action="store_true")
    args = parser.parse_args()

    print()
    print("╔═══════════════════════════════════════════════╗")
    print("║  Slab Frame Collector                          ║")
    print("║  Press F4 to capture frame with slab visible   ║")
    print("║  Press ESC to stop                             ║")
    print("╚═══════════════════════════════════════════════╝")
    print()

    # --- ROI ---
    roi_path = CONFIGS_DIR / "roi.json"

    if args.select_roi or not roi_path.exists():
        region = select_roi()
        if region is None:
            return
        roi_path.parent.mkdir(parents=True, exist_ok=True)
        with open(roi_path, "w") as f:
            json.dump({"region": list(region)}, f, indent=2)
        print(f"  ✓ ROI saved: {region}")
    else:
        with open(roi_path) as f:
            region = tuple(json.load(f)["region"])
        print(f"  Using saved ROI: {region}")

    existing = len(list(FRAMES_DIR.glob("*.png")))
    print(f"  Existing frames: {existing}")
    print(f"  Save dir: {FRAMES_DIR}")
    print(f"  Monitor: {args.monitor}")
    print()

    camera = dxcam.create(device_idx=0, output_idx=args.monitor)
    camera.start(region=region, target_fps=30)  # <-- region applied here

    captured = 0
    should_capture = False
    should_stop = False

    def on_press(key):
        nonlocal should_capture, should_stop
        if key == keyboard.Key.f4:
            should_capture = True
        elif key == keyboard.Key.esc:
            should_stop = True

    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    print("  Listening for F4 (capture) / ESC (stop)...\n")

    try:
        while not should_stop:
            time.sleep(0.05)

            if should_capture:
                should_capture = False
                frame = camera.get_latest_frame()
                if frame is not None:
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    filename = f"slab_{timestamp}.png"
                    cv2.imwrite(str(FRAMES_DIR / filename), frame_bgr)
                    captured += 1
                    print(f"  [{captured}] Captured: {filename} ({frame_bgr.shape[1]}x{frame_bgr.shape[0]})")

    except KeyboardInterrupt:
        pass

    camera.stop()
    listener.stop()
    print(f"\n  Done! Captured {captured} frames")
    print(f"  Total frames: {existing + captured}")
    print(f"  Next: py scripts/training/annotate_slab_frames.py")


if __name__ == "__main__":
    main()