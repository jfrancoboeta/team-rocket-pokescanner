"""
PokéScanner — Auto-Crop Slab Labels from Training Frames

Runs the slab YOLO detector on every image in data/slab_training/frames/,
crops the detected label region, and saves it to data/slab_labels/unsorted/.
Images where no label is detected are skipped.

After running: manually drag crops from unsorted/ into the correct
  data/slab_labels/<COMPANY>/<label_type>/  folder,
then re-run scripts/index/build_slab_embeddings.py.

Usage:
  python scripts/training/crop_slab_labels.py
  python scripts/training/crop_slab_labels.py --conf 0.4          # lower detection threshold
  python scripts/training/crop_slab_labels.py --frames path/to/   # custom frames folder
  python scripts/training/crop_slab_labels.py --pad 10            # padding around crop (px)
"""

import argparse
import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "data" / "slab_training" / "frames" / "downloaded"
UNSORTED_DIR = PROJECT_ROOT / "data" / "slab_labels" / "unsorted"
YOLO_MODEL_PATH = PROJECT_ROOT / "models" / "slab_detector.pt"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def crop_label(frame: np.ndarray, obb_box, pad: int = 8) -> np.ndarray | None:
    """Crop the label region from an OBB detection with optional padding."""
    h, w = frame.shape[:2]
    pts = obb_box.xyxyxyxy.cpu().numpy().astype(int).reshape(-1, 2)
    sx = max(0, pts[:, 0].min() - pad)
    sy = max(0, pts[:, 1].min() - pad)
    ex = min(w, pts[:, 0].max() + pad)
    ey = min(h, pts[:, 1].max() + pad)
    if ex - sx < 10 or ey - sy < 10:
        return None
    return frame[sy:ey, sx:ex]


def main():
    parser = argparse.ArgumentParser(description="PokéScanner — Slab Label Auto-Cropper")
    parser.add_argument("--frames", type=str, default=str(DEFAULT_FRAMES_DIR),
                        help=f"Folder of source frames (default: {DEFAULT_FRAMES_DIR})")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="YOLO detection confidence threshold (default: 0.4)")
    parser.add_argument("--pad", type=int, default=8,
                        help="Padding in pixels around each crop (default: 8)")
    parser.add_argument("--all-detections", action="store_true",
                        help="Save all detections per frame, not just the highest-confidence one")
    args = parser.parse_args()

    frames_dir = Path(args.frames)

    print()
    print("╔══════════════════════════════════════════════╗")
    print("║  PokéScanner — Slab Label Auto-Cropper       ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    if not YOLO_MODEL_PATH.exists():
        print(f"  ✗ Slab detector not found: {YOLO_MODEL_PATH}")
        print(f"    Train it first: py scripts/training/retrain_slab_yolo.py")
        return

    if not frames_dir.exists():
        print(f"  ✗ Frames folder not found: {frames_dir}")
        print(f"    Expected: data/slab_training/frames/")
        return

    image_files = [f for f in sorted(frames_dir.rglob("*")) if f.suffix.lower() in IMG_EXTS]
    if not image_files:
        print(f"  ✗ No images found in {frames_dir}")
        return

    UNSORTED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  Loading YOLO model: {YOLO_MODEL_PATH.name}")
    from ultralytics import YOLO
    model = YOLO(str(YOLO_MODEL_PATH))
    print(f"  ✓ Model loaded")
    print(f"  Source frames : {frames_dir} ({len(image_files)} images)")
    print(f"  Output        : {UNSORTED_DIR}")
    print(f"  Conf threshold: {args.conf}")
    print()

    saved = 0
    skipped_no_det = 0
    skipped_exists = 0

    for img_path in image_files:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        results = model(frame, conf=args.conf, verbose=False)
        obb = results[0].obb if results and results[0].obb is not None else None

        if obb is None or len(obb) == 0:
            skipped_no_det += 1
            continue

        # Sort detections by confidence descending
        confs = obb.conf.cpu().numpy()
        order = confs.argsort()[::-1]
        n_to_save = len(order) if args.all_detections else 1

        for rank in range(n_to_save):
            idx = order[rank]
            crop = crop_label(frame, obb[idx], pad=args.pad)
            if crop is None:
                continue

            suffix = f"_{rank}" if args.all_detections and n_to_save > 1 else ""
            out_name = f"{img_path.stem}{suffix}.jpg"
            out_path = UNSORTED_DIR / out_name

            if out_path.exists():
                skipped_exists += 1
                continue

            cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
            conf_val = float(confs[idx])
            print(f"  ✓ {img_path.name:40s} → {out_name}  (conf {conf_val:.2f})")

    print()
    print(f"  ─────────────────────────────────────────")
    print(f"  Saved    : {saved} crops")
    print(f"  No label : {skipped_no_det} frames skipped")
    print(f"  Already  : {skipped_exists} already existed")
    print()
    print(f"  Next: manually move crops from unsorted/ into:")
    print(f"    data/slab_labels/<COMPANY>/<label_type>/")
    print(f"  Then run: py scripts/index/build_slab_embeddings.py")


if __name__ == "__main__":
    main()
