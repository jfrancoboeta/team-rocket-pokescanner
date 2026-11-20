"""Interactive capture-region selector (`py main.py --select-roi`)."""

import json
import numpy as np

from pokescanner.paths import PROJECT_ROOT


def select_roi_interactive(monitor_idx: int = 0) -> tuple:
    import cv2

    print("  ═══ REGION SELECTOR ═══")
    print("  1. Position your Whatnot stream where you want it")
    print("  2. Press Enter when ready")
    input("  Press Enter...")

    try:
        import dxcam
        camera = dxcam.create(output_idx=monitor_idx, output_color="BGR")
        screenshot = camera.grab()
        del camera
    except Exception:
        import mss
        with mss.mss() as sct:
            shot = sct.grab(sct.monitors[monitor_idx + 1])
            screenshot = np.array(shot)[:, :, :3]

    if screenshot is None:
        print("  ✗ Failed to capture screen")
        return None

    display = (screenshot.astype(np.float32) * 0.5).astype(np.uint8)
    h, w = display.shape[:2]
    scale = min(1200 / w, 1200 / h, 1.0)
    if scale < 1.0:
        display = cv2.resize(display, (int(w * scale), int(h * scale)))

    cv2.putText(display, "Draw rectangle over STREAM area. ENTER=confirm, ESC=cancel",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    roi = cv2.selectROI("PokéScanner — Select Stream Region", display, showCrosshair=True)
    cv2.destroyAllWindows()

    if roi[2] == 0 or roi[3] == 0:
        print("  Selection cancelled.")
        return None

    x, y, rw, rh = roi
    if scale < 1.0:
        x, y, rw, rh = int(x/scale), int(y/scale), int(rw/scale), int(rh/scale)

    region = (x, y, x + rw, y + rh)
    roi_path = PROJECT_ROOT / "configs" / "roi.json"
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    with open(roi_path, "w") as f:
        json.dump({"region": list(region), "monitor": monitor_idx}, f, indent=2)

    print(f"  ✓ Region saved: {region} ({rw}×{rh} pixels)")
    return region
