"""
PokéScanner — Card detector evaluation through the scanner's own CardDetector.detect() (#9)

Runs each model on a folder of frames with YOLO-OBB labels ("0 x1 y1 ... x4 y4",
normalized; an empty label file is a frame with no card) and reports, per model:

  scanner pick   the top-ranked detection only (the card the scanner crops)
  all boxes      every detection that survives CardDetector's size filter

each with miss rate, false-alarm rate, precision and recall plus 95% Wilson
intervals (pokescanner/evaluation/metrics.py), and mAP50 / mAP50-95 from
Ultralytics val on the same frames. CardDetector runs YOLO at conf 0.30, the
scanner's setting, on the .pt weights (a TensorRT .engine next to them is
ignored so both models run the same way). Each frame is scored on its own
(recency from the previous frame is cleared). Without --split, frames with no
label file are skipped. With --split, a frame marked negative may have no label
file and counts as a frame with no card; a positive one without a label is an error.

Usage:
  py scripts/eval/evaluate_detection.py --name val --frames data/train_frames --labels data/train_labels --split configs/splits/card_detector_val.txt
  py scripts/eval/evaluate_detection.py --name test --frames data/test_unseen/frames --labels data/test_unseen/labels --presence data/test_unseen/presence.json --hard-frames data/test_unseen/hard_frames

Default models: models/card_detector.pt and models/card_detector_v2.pt (repeat --model to change).
With --presence (a frame -> present/absent JSON, e.g. data/test_unseen/presence.json) it also
reports frame-level rates that need no boxes: card found = share of present frames where
detect() returns anything, false trigger = share of absent frames where it does. Frames not in
--frames are looked up in --hard-frames and counted as hard.
Writes results/detection_<name>.json and results/detection_<name>.md.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from pokescanner.detection.card_detector import CardDetector  # noqa: E402
from pokescanner.evaluation.metrics import evaluate, rate  # noqa: E402

DEFAULT_MODELS = ["models/card_detector.pt", "models/card_detector_v2.pt"]
IMG_SIZE = 1024  # retrain_yolo.py trains at 1024
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def list_frames(frames_dir: Path, labels_dir: Path, split: Path | None) -> tuple[list[Path], int]:
    """Frames to score and how many were skipped for having no label file."""
    if split:
        rows = [ln.split("\t") for ln in split.read_text().splitlines()
                if ln.strip() and not ln.startswith("#")]
        frames = []
        for row in rows:
            f = frames_dir / row[0].strip()
            kind = row[1].strip() if len(row) > 1 else ""
            if not (labels_dir / f"{f.stem}.txt").exists() and kind != "negative":
                sys.exit(f"No label file for {f.name} ({kind or 'unmarked'} in {split.name})")
            frames.append(f)
        skipped = 0
    else:
        all_frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        frames = [f for f in all_frames if (labels_dir / f"{f.stem}.txt").exists()]
        skipped = len(all_frames) - len(frames)
    missing = [f for f in frames if not f.exists()]
    if missing:
        sys.exit(f"Missing frames, e.g. {missing[0]}")
    return frames, skipped


def read_label(path: Path, w: int, h: int) -> list[np.ndarray]:
    """Ground-truth boxes in pixels. Corners are put in convex order, since labels are hand-clicked.
    A missing file (a split negative) means no card."""
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        vals = line.split()
        if len(vals) != 9:
            continue
        pts = np.array(vals[1:], dtype=np.float32).reshape(4, 2) * [w, h]
        boxes.append(cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2))
    return boxes


def load_detector(model: Path) -> CardDetector:
    from ultralytics import YOLO
    detector = CardDetector()
    detector.yolo_model = YOLO(str(model), task="obb")  # the .pt itself, never a .engine beside it
    return detector


def detect(detector: CardDetector, f: Path) -> tuple[np.ndarray, list]:
    img = cv2.imread(str(f))
    if img is None:
        sys.exit(f"Could not read {f}")
    detector._prev_detections = []              # score each frame on its own
    return img, detector.detect(img)            # sorted best first by total_score


def run_detector(detector: CardDetector, frames: list[Path], labels_dir: Path) -> tuple[list, list]:
    top1, every = [], []
    for f in frames:
        img, dets = detect(detector, f)
        gts = read_label(labels_dir / f"{f.stem}.txt", img.shape[1], img.shape[0])
        preds = [(d.corners, d.total_score) for d in dets]
        top1.append((preds[:1], gts))
        every.append((preds, gts))
    return top1, every


def presence_rates(detector: CardDetector, presence: dict, frames_dir: Path, hard_dir: Path | None) -> dict:
    """Frame-level card found / false trigger from by-eye present/absent marks."""
    hits = {"clear": [0, 0], "hard": [0, 0], "absent": [0, 0]}
    for name, state in presence.items():
        if state not in ("present", "absent"):
            sys.exit(f"Unknown presence state {state!r} for {name}")
        f, group = frames_dir / name, "clear"
        if not f.exists():
            f, group = (hard_dir / name if hard_dir else f), "hard"
        if not f.exists():
            sys.exit(f"Frame in presence file not found: {name}")
        key = group if state == "present" else "absent"
        hits[key][0] += bool(detect(detector, f)[1])
        hits[key][1] += 1
    (kc, nc), (kh, nh), (ka, na) = hits["clear"], hits["hard"], hits["absent"]
    return {"card_found": rate(kc + kh, nc + nh), "card_found_clear": rate(kc, nc),
            "card_found_hard": rate(kh, nh), "false_trigger": rate(ka, na)}


def ultralytics_map(model: Path, frames: list[Path], labels_dir: Path) -> dict:
    """mAP50 / mAP50-95 from Ultralytics val on exactly these frames."""
    from ultralytics import YOLO
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "images" / "val").mkdir(parents=True)
        (root / "labels" / "val").mkdir(parents=True)
        for f in frames:  # copies, since symlinks need admin or Developer Mode on Windows
            shutil.copy2(f, root / "images" / "val" / f.name)
            label, dst = labels_dir / f"{f.stem}.txt", root / "labels" / "val" / f"{f.stem}.txt"
            if label.exists():
                shutil.copy2(label, dst)
            else:
                dst.touch()
        yaml = root / "data.yaml"
        yaml.write_text(f"path: {root.as_posix()}\ntrain: images/val\nval: images/val\nnames:\n  0: card\n")
        m = YOLO(str(model), task="obb").val(data=str(yaml), imgsz=IMG_SIZE, batch=8, plots=False, verbose=False)
    return {"map50": float(m.box.map50), "map50_95": float(m.box.map)}


def fmt(r: dict) -> str:
    if r["rate"] is None:
        return f"n/a (0/{r['n']})"
    lo, hi = r["ci95"]
    return f"{r['rate']:.1%} ({r['k']}/{r['n']}) [{lo:.1%}, {hi:.1%}]"


def markdown(name: str, results: dict, n_frames: int, skipped: int) -> str:
    models = list(results)
    out = [f"# Card detector: {name}", "",
           f"{n_frames} frames ({skipped} without a label skipped). "
           "CardDetector.detect(), YOLO conf 0.30. Rate (k/n) [95% Wilson interval].", ""]
    for view in ("scanner_pick", "all_boxes"):
        out += [f"## {view.replace('_', ' ')}", "", "| Metric | " + " | ".join(models) + " |",
                "|---|" + "---|" * len(models)]
        for metric in ("miss_rate", "false_alarm_rate", "precision", "recall"):
            out.append(f"| {metric.replace('_', ' ')} | " + " | ".join(fmt(results[m][view][metric]) for m in models) + " |")
        out.append("")
    out += ["## Ultralytics val", "", "| Metric | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for key in ("map50", "map50_95"):
        out.append(f"| {key.replace('_', '-')} | " + " | ".join(f"{results[m]['ultralytics'][key]:.3f}" for m in models) + " |")
    if "presence" in results[models[0]]:
        out += ["", "## Frame level (presence file, marked by eye)", "",
                "| Metric | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for key in ("card_found", "card_found_clear", "card_found_hard", "false_trigger"):
            out.append(f"| {key.replace('_', ' ')} | " + " | ".join(fmt(results[m]["presence"][key]) for m in models) + " |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="Output name, e.g. val or test")
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--split", type=Path, help="Optional list of frame names to use (configs/splits/*.txt)")
    ap.add_argument("--model", action="append", type=Path, help="Repeatable; default v1 and v2")
    ap.add_argument("--presence", type=Path, help="Optional frame -> present/absent JSON")
    ap.add_argument("--hard-frames", type=Path, help="Folder with presence frames that are not in --frames")
    args = ap.parse_args()

    models = [m if m.is_absolute() else PROJECT_ROOT / m for m in (args.model or map(Path, DEFAULT_MODELS))]
    frames_dir = args.frames if args.frames.is_absolute() else PROJECT_ROOT / args.frames
    labels_dir = args.labels if args.labels.is_absolute() else PROJECT_ROOT / args.labels
    split = None if args.split is None else (args.split if args.split.is_absolute() else PROJECT_ROOT / args.split)
    presence = None if args.presence is None else json.loads(
        (args.presence if args.presence.is_absolute() else PROJECT_ROOT / args.presence).read_text())
    hard_dir = None if args.hard_frames is None else (
        args.hard_frames if args.hard_frames.is_absolute() else PROJECT_ROOT / args.hard_frames)

    frames, skipped = list_frames(frames_dir, labels_dir, split)
    if not frames:
        sys.exit("No frames found")
    print(f"{len(frames)} frames, {skipped} skipped (no label)")

    results = {}
    for model in models:
        print(f"\n== {model.name}")
        detector = load_detector(model)
        top1, every = run_detector(detector, frames, labels_dir)
        results[model.name] = {
            "scanner_pick": evaluate(top1),
            "all_boxes": evaluate(every),
            "ultralytics": ultralytics_map(model, frames, labels_dir),
        }
        if presence:
            results[model.name]["presence"] = presence_rates(detector, presence, frames_dir, hard_dir)

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    meta = {"name": args.name, "frames": str(args.frames), "labels": str(args.labels),
            "split": str(args.split) if args.split else None,
            "presence": str(args.presence) if args.presence else None, "n_frames": len(frames), "skipped": skipped}
    (out_dir / f"detection_{args.name}.json").write_text(json.dumps({**meta, "models": results}, indent=2))
    md = markdown(args.name, results, len(frames), skipped)
    (out_dir / f"detection_{args.name}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
