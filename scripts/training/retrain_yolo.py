"""
PokéScanner — Retrain YOLO Card Detector on Real Stream Data (Improved)

Now includes:
• Negative samples (frames with no visible card) — just like your slab trainer
• Fine-tuning from existing card_detector.pt if available
• Default batch-size=16 (your sweet spot)
• Default image size=1024
• Workers=8

Uses your annotated frames from collect_frames + annotate_frames.

Usage:
  py scripts/training/retrain_yolo.py
  py scripts/training/retrain_yolo.py --epochs 100
  py scripts/training/retrain_yolo.py --batch-size 16
  py scripts/training/retrain_yolo.py --build-only
"""

import shutil
import random
import argparse
import glob
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRAMES_DIR = PROJECT_ROOT / "data" / "train_frames"
LABELS_DIR = PROJECT_ROOT / "data" / "train_labels"
DATASET_DIR = PROJECT_ROOT / "data" / "yolo_real_dataset"
MODELS_DIR = PROJECT_ROOT / "models"


def build_dataset(val_split: float = 0.2):
    """Split ALL frames (positives + negatives) into train/val sets."""

    frames = sorted(FRAMES_DIR.glob("*.jpg"))
    if not frames:
        print("  ✗ No frames found!")
        print(f"    Frames dir: {FRAMES_DIR}")
        return False

    dataset = []
    positives = 0
    negatives = 0

    for f in frames:
        label = LABELS_DIR / f"{f.stem}.txt"
        # Positive only if label file exists, has content, and is not a skipped marker
        if (label.exists() and
            label.stat().st_size > 0 and
            label.stem != "_skipped"):
            dataset.append((f, label))   # positive
            positives += 1
        else:
            dataset.append((f, None))    # negative — no card visible
            negatives += 1

    print(f"  Positives: {positives} | Negatives: {negatives} | Total: {len(dataset)}")

    if not dataset:
        print("  ✗ No frames to use!")
        return False

    # Shuffle and split
    random.seed(42)
    random.shuffle(dataset)

    val_count = max(1, int(len(dataset) * val_split))
    val_set = dataset[:val_count]
    train_set = dataset[val_count:]

    print(f"  Train: {len(train_set)} | Val: {val_count}")

    # Create dataset structure
    for split in ["train", "val"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Copy files (images always, labels only for positives)
    for split_name, split_data in [("train", train_set), ("val", val_set)]:
        for frame_path, label_path in split_data:
            # Copy image
            dst_img = DATASET_DIR / "images" / split_name / frame_path.name
            shutil.copy2(frame_path, dst_img)

            # Copy label or create empty file for negatives
            dst_label = DATASET_DIR / "labels" / split_name / f"{frame_path.stem}.txt"
            if label_path is not None and label_path.exists():
                shutil.copy2(label_path, dst_label)
            else:
                dst_label.write_text("")  # empty = negative sample for YOLO

    # Write dataset.yaml
    yaml_content = f"""path: {DATASET_DIR.resolve()}
train: images/train
val: images/val

names:
  0: card
"""
    yaml_path = DATASET_DIR / "dataset.yaml"
    yaml_path.write_text(yaml_content)
    print(f"  Dataset written to: {DATASET_DIR}")

    return True


def train(epochs: int = 150, batch_size: int = -1, img_size: int = 1024):
    """Fine-tune YOLO-OBB on the real dataset (with negatives)."""

    from ultralytics import YOLO

    yaml_path = DATASET_DIR / "dataset.yaml"
    if not yaml_path.exists():
        print("  ✗ dataset.yaml not found. Run build_dataset first.")
        return

    # Fine-tune from existing model if available (same improvement you made for slab)
    base_model = MODELS_DIR / "card_detector.pt"
    if base_model.exists():
        print(f"  Fine-tuning from existing card_detector.pt...")
        model = YOLO(str(base_model))
    else:
        print(f"  No card_detector.pt found, starting from yolov8n-obb.pt...")
        model = YOLO("yolov8n-obb.pt")

    print(f"\n  ═══ TRAINING ═══")
    print(f"  Model:      YOLOv8n-OBB (fine-tuned with negatives)")
    print(f"  Data:       Real stream frames (positives + negatives)")
    print(f"  Epochs:     {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")
    print()

    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        workers=8,
        name="pokescanner_real",
        project=str(PROJECT_ROOT / "runs" / "obb"),
        exist_ok=True,
        patience=25,
        save=True,
        plots=True,
        verbose=True,
        # Augmentation (same as before)
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=15,
        translate=0.15,
        scale=0.4,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.1,
    )

    # Copy best model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_src = PROJECT_ROOT / "runs" / "obb" / "pokescanner_real" / "weights" / "best.pt"
    best_dst = MODELS_DIR / "card_detector.pt"

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"\n  ✓ Model saved to: {best_dst}")
    else:
        # Fallback search
        candidates = glob.glob(str(PROJECT_ROOT / "runs" / "obb" / "pokescanner_real*" / "weights" / "best.pt"))
        if candidates:
            shutil.copy2(candidates[-1], best_dst)
            print(f"\n  ✓ Model saved to: {best_dst}")
        else:
            print(f"\n  ⚠ Could not find best.pt — check runs/obb/ manually")

    print(f"\n  Done! Test with: py main.py --demo")


def main():
    parser = argparse.ArgumentParser(description="Retrain YOLO Card Detector (with negatives & improvements from slab trainer)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)      # ← your sweet spot
    parser.add_argument("--img-size", type=int, default=1024)      # ← higher resolution
    parser.add_argument("--build-only", action="store_true", help="Just build dataset, don't train")
    args = parser.parse_args()

    print()
    print("╔════════════════════════════════════════════════════╗")
    print("║  YOLO Card Detector Retraining — Real Stream Data  ║")
    print("║               (with negatives + fine-tuning)       ║")
    print("╚════════════════════════════════════════════════════╝")
    print()

    # Step 1: Build dataset (now includes negatives)
    print("  ── Building dataset ──")
    if not build_dataset():
        return

    if args.build_only:
        print("\n  Dataset built. Run without --build-only to train.")
        return

    # Step 2: Train
    print("\n  ── Starting training ──")
    train(epochs=args.epochs, batch_size=args.batch_size, img_size=args.img_size)


if __name__ == "__main__":
    main()