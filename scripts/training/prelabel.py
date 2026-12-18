"""
PokéScanner — Draft card boxes with the current detector (model-assisted labelling)

Runs the YOLO-OBB card detector over a folder of frames and writes drafts.json:
for each frame the most confident box (pixel corners + confidence), or "no card".
review_labels.py then shows each draft for a quick confirm / fix.

The low default confidence (0.10) is on purpose: it is easier to reject a wrong box
than to draw a missing one, and the confidence is kept so the reviewer (and
--auto-accept) can tell sure drafts from guesses.

Usage:
  py scripts/training/prelabel.py data/auto_frames/session_20261218_090000
  py scripts/training/prelabel.py <frames> --model models/slab_detector.pt   # slab labels instead
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

IMAGE_EXT = (".jpg", ".jpeg", ".png")


def main():
    ap = argparse.ArgumentParser(description="Draft YOLO-OBB boxes for review")
    ap.add_argument("frames", type=Path, help="Folder of frames (e.g. an auto_capture session)")
    ap.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "card_detector.pt")
    ap.add_argument("--imgsz", type=int, default=1024, help="Detector input size (the .pt was trained at 1024)")
    ap.add_argument("--conf", type=float, default=0.10, help="Lowest confidence kept as a draft")
    ap.add_argument("--out", type=Path, default=None, help="drafts.json path (default: inside the frames folder)")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO
    from pokescanner.labeling import order_corners

    frames = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not frames:
        raise SystemExit(f"  ✗ No images in {args.frames}")
    model = YOLO(str(args.model), task="obb")
    out_path = args.out or args.frames / "drafts.json"
    drafts = json.loads(out_path.read_text()) if out_path.exists() else {}

    todo = [f for f in frames if f.name not in drafts]
    print(f"  {len(frames)} frames, {len(todo)} to draft with {args.model.name} (imgsz {args.imgsz}, conf ≥ {args.conf})")
    for i, f in enumerate(todo, 1):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        r = model.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        entry = {"size": [w, h], "corners": None, "conf": 0.0}
        if r.obb is not None and len(r.obb):
            best = int(r.obb.conf.argmax())
            corners = order_corners(r.obb.xyxyxyxy[best].cpu().numpy())
            entry.update(corners=corners.round(1).tolist(), conf=round(float(r.obb.conf[best]), 4))
        drafts[f.name] = entry
        if i % 100 == 0 or i == len(todo):
            out_path.write_text(json.dumps(drafts))
            print(f"    {i}/{len(todo)}", flush=True)
    out_path.write_text(json.dumps(drafts))

    confs = [d["conf"] for d in drafts.values() if d["corners"] is not None]
    n_none = sum(d["corners"] is None for d in drafts.values())
    bands = [(0.85, 1.01), (0.5, 0.85), (args.conf, 0.5)]
    print(f"\n  Drafts: {len(confs)} with a box, {n_none} with no card")
    for lo, hi in bands:
        print(f"    confidence {lo:.2f}–{min(hi, 1):.2f}: {sum(lo <= c < hi for c in confs)}")
    print(f"\n  Next: py scripts/training/review_labels.py {args.frames.as_posix()}")


if __name__ == "__main__":
    main()
