"""
PokéScanner — Training Frame Collector

Browse different Whatnot streams, press F2 to capture frames.
These frames will be annotated and used to train YOLO to detect
only the main auction card.

Usage:
  py scripts/training/collect_frames.py              # Use saved ROI
  py scripts/training/collect_frames.py --select-roi # Re-select ROI first

Controls:
  F2   = Capture current frame
  F4   = Quit
"""

import sys
import time
import json
import ctypes
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "data" / "train_frames"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-roi", action="store_true")
    args = parser.parse_args()

    print()
    print("╔════════════════════════════════════════════╗")
    print("║  Training Frame Collector                   ║")
    print("║  Browse streams, press F2 to capture        ║")
    print("╚════════════════════════════════════════════╝")
    print()

    # ROI
    roi_path = CONFIGS_DIR / "roi.json"

    if args.select_roi or not roi_path.exists():
        import numpy as np
        import cv2
        import dxcam

        print("  Position your stream, press Enter...")
        input()

        camera = dxcam.create(output_color="BGR")
        screenshot = camera.grab()
        del camera

        if screenshot is None:
            print("  ✗ Failed to capture screen")
            return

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
            return

        x, y, rw, rh = roi
        if scale < 1.0:
            x, y, rw, rh = int(x/scale), int(y/scale), int(rw/scale), int(rh/scale)

        region = (x, y, x + rw, y + rh)
        roi_path.parent.mkdir(parents=True, exist_ok=True)
        with open(roi_path, "w") as f:
            json.dump({"region": list(region)}, f, indent=2)
        print(f"  ✓ ROI saved: {region}")
    else:
        with open(roi_path) as f:
            region = tuple(json.load(f)["region"])
        print(f"  Using saved ROI: {region}")

    # Create output folder
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = len(list(OUTPUT_DIR.glob("*.jpg")))
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Existing frames: {existing}")

    # Start capture
    import dxcam
    import cv2
    camera = dxcam.create(output_color="BGR")
    camera.start(region=region, target_fps=30)

    # Keyboard listener
    from pynput import keyboard

    captured = existing
    last_frame = None
    should_capture = False
    should_quit = False

    def on_press(key):
        nonlocal should_capture, should_quit
        if key == keyboard.Key.f2:
            should_capture = True
        elif key == keyboard.Key.f4:
            should_quit = True

    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    print(f"\n  ═══ COLLECTING ═══")
    print(f"  F2 = capture frame")
    print(f"  F4 = quit")
    print(f"  (Works while Chrome is focused!)\n")

    try:
        while not should_quit:
            frame = camera.get_latest_frame()
            if frame is not None:
                last_frame = frame

            if should_capture and last_frame is not None:
                should_capture = False
                captured += 1

                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"frame_{ts}.jpg"
                filepath = OUTPUT_DIR / filename
                cv2.imwrite(str(filepath), last_frame)

                print(f"  ✓ [{captured}] Saved: {filename}")

            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        listener.stop()

    print(f"\n  Done! {captured} total frames in {OUTPUT_DIR}")
    print(f"\n  Next step: py scripts/training/annotate_frames.py")


if __name__ == "__main__":
    main()
