"""
PokéScanner — Retrain Slab Label Detector on Real Stream Data

Uses annotated frames from collect_slab_frames + annotate_slab_frames
to fine-tune a YOLO-OBB model that detects slab labels.

Usage:
  py scripts/training/retrain_slab_yolo.py
  py scripts/training/retrain_slab_yolo.py --epochs 100
  py scripts/training/retrain_slab_yolo.py --batch-size 8
  py scripts/training/retrain_slab_yolo.py --build-only
"""

import shutil
import random
import argparse
import glob
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRAMES_DIR = PROJECT_ROOT / "data" / "slab_training" / "frames"   # ← correct
LABELS_DIR = PROJECT_ROOT / "data" / "slab_training" / "labels"   # ← correct
DATASET_DIR = PROJECT_ROOT / "data" / "slab_real_dataset"
MODELS_DIR = PROJECT_ROOT / "models"


def build_dataset(val_split: float = 0.2):
    """Split annotated slab frames into train/val (includes negatives)."""

    frames = sorted(FRAMES_DIR.glob("*.png"))
    if not frames:
        print("  ✗ No frames found!")
        print(f"    Frames dir: {FRAMES_DIR}")
        return False

    dataset = []
    positives = 0
    negatives = 0

    for f in frames:
        label = LABELS_DIR / f"{f.stem}.txt"
        if label.exists() and label.stat().st_size > 0 and label.stem != "_skipped":
            dataset.append((f, label))   # positive
            positives += 1
        else:
            dataset.append((f, None))    # negative — no slab label visible
            negatives += 1

    print(f"  Positives: {positives} | Negatives: {negatives} | Total: {len(dataset)}")

    random.seed(42)
    random.shuffle(dataset)

    val_count = max(1, int(len(dataset) * val_split))
    val_set = dataset[:val_count]
    train_set = dataset[val_count:]

    print(f"  Train: {len(train_set)} | Val: {val_count}")

    for split in ["train", "val"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split_name, split_data in [("train", train_set), ("val", val_set)]:
        for frame_path, label_path in split_data:
            shutil.copy2(frame_path, DATASET_DIR / "images" / split_name / frame_path.name)

            dst_label = DATASET_DIR / "labels" / split_name / f"{frame_path.stem}.txt"
            if label_path is not None and label_path.exists():
                shutil.copy2(label_path, dst_label)
            else:
                dst_label.write_text("")  # empty = negative sample for YOLO

    yaml_content = f"""path: {DATASET_DIR.resolve()}
train: images/train
val: images/val

names:
  0: slab_label
"""
    (DATASET_DIR / "dataset.yaml").write_text(yaml_content)
    print(f"  Dataset written to: {DATASET_DIR}")
    return True


def train(epochs: int = 150, batch_size: int = -1, img_size: int = 1024):
    """Fine-tune YOLO-OBB on real slab frames."""
    from ultralytics import YOLO

    yaml_path = DATASET_DIR / "dataset.yaml"
    if not yaml_path.exists():
        print("  ✗ dataset.yaml not found. Run with --build-only first.")
        return

    # Fine-tune from existing slab model if available, else pretrained base
    base_model = MODELS_DIR / "slab_detector.pt"
    if base_model.exists():
        print(f"  Fine-tuning from existing slab_detector.pt...")
        model = YOLO(str(base_model))
    else:
        print(f"  No slab_detector.pt found, starting from yolov8n-obb.pt...")
        model = YOLO("yolov8n-obb.pt")

    print(f"\n  ═══ TRAINING ═══")
    print(f"  Data:       Real slab stream frames")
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
        name="slab_detector_real",
        project=str(PROJECT_ROOT / "runs" / "obb"),
        exist_ok=True,
        patience=25,
        save=True,
        plots=True,
        verbose=True,
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=15,
        translate=0.15,
        scale=0.4,
        fliplr=0.0,   # label orientation matters
        flipud=0.0,
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.1,
    )

    best_src = PROJECT_ROOT / "runs" / "obb" / "slab_detector_real" / "weights" / "best.pt"
    best_dst = MODELS_DIR / "slab_detector.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"\n  ✓ Model saved to: {best_dst}")
    else:
        candidates = glob.glob(
            str(PROJECT_ROOT / "runs" / "obb" / "slab_detector_real*" / "weights" / "best.pt")
        )
        if candidates:
            shutil.copy2(candidates[-1], best_dst)
            print(f"\n  ✓ Model saved to: {best_dst}")
        else:
            print(f"\n  ⚠ Could not find best.pt — check runs/obb/ manually")

    print(f"\n  Done! Test with: py main.py --overlay")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=-1)
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    print()
    print("╔════════════════════════════════════════════════╗")
    print("║  Slab Detector Retrain — Real Stream Data       ║")
    print("╚════════════════════════════════════════════════╝")
    print()

    print("  ── Building dataset ──")
    if not build_dataset():
        return

    if args.build_only:
        print("\n  Dataset built. Run without --build-only to train.")
        return

    print("\n  ── Starting training ──")
    train(epochs=args.epochs, batch_size=args.batch_size, img_size=args.img_size)


if __name__ == "__main__":
    main()