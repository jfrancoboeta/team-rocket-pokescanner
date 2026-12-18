"""
PokéScanner — Automatic frame capture from several streams at once

Watch several streams side by side (tiled browser windows, or long recorded
breaks/auctions) and this saves frames from every tile on its own: one screen grab
every --interval seconds, cropped per region, skipping near-duplicates, frozen video
and black screens. You only swap a stream when it gets boring. Nothing is automated
on any website: it captures your own screen while you watch.

Usage:
  py scripts/training/auto_capture.py --select-regions          # draw one box per stream tile (once)
  py scripts/training/auto_capture.py                            # capture until F10
  py scripts/training/auto_capture.py --minutes 60 --interval 2  # stop after an hour
  py scripts/training/auto_capture.py --monitor 1                # tiles on a second screen

Controls (work while the browser is focused):
  F9   pause / resume
  F10  stop

Output: data/auto_frames/<session>/<region>_<time>.jpg plus index.csv.
Next:   py scripts/training/prelabel.py data/auto_frames/<session>
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

REGIONS_PATH = PROJECT_ROOT / "configs" / "capture_regions.json"
OUT_ROOT = PROJECT_ROOT / "data" / "auto_frames"


def rel(path: Path) -> str:
    """Path relative to the repo for messages, or as given if it lives elsewhere."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def select_regions(monitor: int) -> list:
    """Draw one rectangle per stream tile on a screenshot; returns [{name, region}]."""
    import cv2
    import dxcam
    import numpy as np
    input("  Arrange your stream windows, then press Enter...")
    cam = dxcam.create(output_idx=monitor, output_color="BGR")
    shot = cam.grab()
    del cam
    if shot is None:
        raise SystemExit("  ✗ Screen capture failed")
    h, w = shot.shape[:2]
    scale = min(1400 / w, 900 / h, 1.0)
    view = cv2.resize((shot * 0.6).astype(np.uint8), (int(w * scale), int(h * scale)))
    cv2.putText(view, "Draw a box over EACH stream video, ENTER after each, ESC when done",
                (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    win = "Select stream tiles"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)  # otherwise it can open behind the browser
    print("  A window opened: drag a box over each stream video, Enter after each, Esc when done")
    boxes = cv2.selectROIs(win, view, showCrosshair=True)
    cv2.destroyAllWindows()
    regions = []
    for i, (x, y, bw, bh) in enumerate(boxes):
        if bw < 50 or bh < 50:
            continue
        x0, y0 = int(x / scale), int(y / scale)
        regions.append({"name": f"tile{i + 1}", "region": [x0, y0, x0 + int(bw / scale), y0 + int(bh / scale)]})
    if not regions:
        raise SystemExit("  ✗ No regions drawn")
    REGIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGIONS_PATH.write_text(json.dumps({"monitor": monitor, "regions": regions}, indent=2))
    print(f"  ✓ Saved {len(regions)} region(s) to {rel(REGIONS_PATH)}")
    return regions


def main():
    ap = argparse.ArgumentParser(description="Automatic multi-stream frame capture")
    ap.add_argument("--select-regions", action="store_true", help="Draw the stream tiles first")
    ap.add_argument("--monitor", type=int, default=0)
    ap.add_argument("--interval", type=float, default=2.0, help="Seconds between screen grabs")
    ap.add_argument("--minutes", type=float, default=0, help="Stop after this long (0 = until F10)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after saving this many (0 = no limit)")
    ap.add_argument("--dup-threshold", type=int, default=10, help="Hash bits; lower keeps more similar frames")
    ap.add_argument("--out", type=Path, default=None, help="Output folder (default: a new session folder)")
    args = ap.parse_args()

    import cv2
    import dxcam
    from pynput import keyboard
    from pokescanner.labeling import Deduper, dhash, is_blank

    if args.select_regions or not REGIONS_PATH.exists():
        regions = select_regions(args.monitor)
    else:
        cfg = json.loads(REGIONS_PATH.read_text())
        regions, args.monitor = cfg["regions"], cfg.get("monitor", args.monitor)
        print(f"  Using {len(regions)} saved region(s) (--select-regions to redraw)")

    out = (args.out or OUT_ROOT / datetime.now().strftime("session_%Y%m%d_%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.csv"
    new_index = not index_path.exists()
    index_file = open(index_path, "a", newline="", encoding="utf-8")
    index = csv.writer(index_file)
    if new_index:
        index.writerow(["file", "region", "time", "dhash"])

    state = {"paused": False, "quit": False}

    def on_press(key):
        if key == keyboard.Key.f9:
            state["paused"] = not state["paused"]
            print("  ⏸ paused" if state["paused"] else "  ▶ resumed", flush=True)
        elif key == keyboard.Key.f10:
            state["quit"] = True

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    cam = dxcam.create(output_idx=args.monitor, output_color="BGR")
    dedup = Deduper(threshold=args.dup_threshold)
    saved = {r["name"]: 0 for r in regions}
    skipped = {"duplicate": 0, "blank": 0}
    t_end = time.time() + args.minutes * 60 if args.minutes else None
    last_report = time.time()
    shot = None

    print(f"\n  Capturing {len(regions)} stream(s) every {args.interval:g}s → {rel(out)}")
    print("  F9 pause/resume · F10 stop\n")
    try:
        while not state["quit"]:
            if t_end and time.time() > t_end:
                break
            if args.max_frames and sum(saved.values()) >= args.max_frames:
                break
            tick = time.time()
            if not state["paused"]:
                grabbed = cam.grab()
                shot = grabbed if grabbed is not None else shot  # None = screen unchanged
                if shot is not None:
                    for r in regions:
                        x0, y0, x1, y1 = r["region"]
                        tile = shot[y0:y1, x0:x1]
                        if tile.size == 0 or is_blank(tile):
                            skipped["blank"] += 1
                            continue
                        h = dhash(tile)
                        if not dedup.is_new(r["name"], h):
                            skipped["duplicate"] += 1
                            continue
                        name = f"{r['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                        cv2.imwrite(str(out / name), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        index.writerow([name, r["name"], f"{tick:.3f}", f"{h:016x}"])
                        saved[r["name"]] += 1
                    index_file.flush()
            if time.time() - last_report > 30:
                last_report = time.time()
                per = ", ".join(f"{k} {v}" for k, v in saved.items())
                print(f"  saved {sum(saved.values())} ({per}) · skipped {skipped['duplicate']} duplicate, "
                      f"{skipped['blank']} blank", flush=True)
            time.sleep(max(0.0, args.interval - (time.time() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        index_file.close()
        del cam

    total = sum(saved.values())
    print(f"\n  Done: {total} new frames in {rel(out)}")
    for k, v in saved.items():
        print(f"    {k}: {v}")
    print(f"  Skipped {skipped['duplicate']} near-duplicates and {skipped['blank']} blank grabs")
    print(f"\n  Next: py scripts/training/prelabel.py {rel(out)}")


if __name__ == "__main__":
    main()
