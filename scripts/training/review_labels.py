"""
PokéScanner — Review detector drafts fast (confirm, fix or reject each one)

Shows every frame with the draft box from prelabel.py and writes YOLO-OBB labels
(same format as annotate_frames.py; empty file = negative).

Keys
  Enter / Space  accept the draft (no draft = confirm "no auction card")
  N              negative: no auction card in this frame (cards only in the background)
  R              redraw: click the 4 corners (TL, TR, BR, BL), Enter to save, Z undo a click, Esc cancel
  D              discard: junk frame (menu, transition, unclear), left out of the dataset
  B              back: undo the previous decision
  Q / Esc        quit (progress is saved; run again to resume)

Usage:
  py scripts/training/review_labels.py data/auto_frames/session_X
  py scripts/training/review_labels.py <frames> --auto-accept 0.85     # training data: accept sure drafts unseen
  py scripts/training/review_labels.py <frames> --order conf           # uncertain drafts first
  py scripts/training/review_labels.py <frames> --test                 # test set: no auto-accept, check every frame
  py scripts/training/review_labels.py <frames> --export-to-training   # copy reviewed frames into data/train_frames + train_labels

Why --test refuses --auto-accept: the drafts come from the detector being evaluated.
Accepting them unseen would grade the model against its own answers.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

WIN = "PokeScanner review"
BAR_H, BAR_W = 80, 900


def screen_fit() -> tuple:
    """Largest frame size that fits the screen. DPI-aware so Windows display scaling
    doesn't stretch the window and shift clicks away from the drawn image."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        user32 = ctypes.windll.user32
        sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        sw, sh = 1920, 1080
    return int(sw * 0.9), int(sh * 0.85) - BAR_H
CORNER_COLORS = [(0, 255, 0), (255, 255, 0), (0, 165, 255), (255, 0, 255)]


def export_to_training(frames_dir: Path, labels_dir: Path, session) -> None:
    dst_f, dst_l = PROJECT_ROOT / "data" / "train_frames", PROJECT_ROOT / "data" / "train_labels"
    dst_f.mkdir(parents=True, exist_ok=True)
    dst_l.mkdir(parents=True, exist_ok=True)
    n = 0
    for frame, decision in session.done.items():
        if decision == "discarded":
            continue
        src_img = frames_dir / frame
        src_lab = labels_dir / (Path(frame).stem + ".txt")
        if src_img.exists() and src_lab.exists():
            shutil.copy2(src_img, dst_f / frame)
            shutil.copy2(src_lab, dst_l / src_lab.name)
            n += 1
    print(f"  ✓ Copied {n} reviewed frames + labels into data/train_frames and data/train_labels")
    print("    Rebuild and retrain: py scripts/training/retrain_yolo.py --build-only, then without --build-only")


def main():
    ap = argparse.ArgumentParser(description="Review detector drafts")
    ap.add_argument("frames", type=Path)
    ap.add_argument("--drafts", type=Path, default=None, help="drafts.json (default: inside the frames folder)")
    ap.add_argument("--labels", type=Path, default=None, help="Output labels folder (default: <frames>/labels)")
    ap.add_argument("--auto-accept", type=float, default=None, help="Accept drafts with confidence ≥ this unseen")
    ap.add_argument("--order", choices=["name", "conf"], default="name", help="conf = least confident first")
    ap.add_argument("--test", action="store_true", help="Building a test set: check every frame, no auto-accept")
    ap.add_argument("--export-to-training", action="store_true", help="Copy reviewed frames into the training folders")
    args = ap.parse_args()

    from pokescanner.labeling import ReviewSession

    drafts_path = args.drafts or args.frames / "drafts.json"
    if not drafts_path.exists():
        raise SystemExit(f"  ✗ {drafts_path} not found: run prelabel.py first")
    drafts = json.loads(drafts_path.read_text())
    labels_dir = args.labels or args.frames / "labels"
    session = ReviewSession(drafts, labels_dir)

    if args.export_to_training:
        if args.test or "test" in str(args.frames).lower():
            raise SystemExit("  ✗ Refusing to copy a test set into the training data")
        export_to_training(args.frames, labels_dir, session)
        return

    if args.auto_accept is not None:
        if args.test or "test" in str(labels_dir).lower():
            raise SystemExit("  ✗ --auto-accept is refused for a test set: the drafts come from the model being tested")
        n = session.auto_accept(args.auto_accept)
        print(f"  Auto-accepted {n} drafts with confidence ≥ {args.auto_accept}")

    import cv2
    import numpy as np

    queue = session.pending()
    if args.order == "conf":
        queue.sort(key=lambda f: drafts[f].get("conf", 0) if drafts[f].get("corners") else 2.0)
    print(f"  {len(queue)} frames to review ({session.counts()['reviewed']} already done)")
    if not queue:
        print(f"  Nothing left. Counts: {session.counts()}")
        return

    max_w, max_h = screen_fit()
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WIN, 10, 10)
    clicks: list = []
    view = {"scale": 1.0, "dx": 0}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and param["drawing"] and len(clicks) < 4:
            x, y = x - view["dx"], y - BAR_H
            if x >= 0 and y >= 0:
                clicks.append((x / view["scale"], y / view["scale"]))

    mouse_state = {"drawing": False}
    cv2.setMouseCallback(WIN, on_mouse, mouse_state)

    def render(img, frame, idx, total):
        d = drafts[frame]
        h, w = img.shape[:2]
        s = min(max_w / w, max_h / h)
        view["scale"] = s
        out = cv2.resize(img, (int(w * s), int(h * s)))
        if mouse_state["drawing"]:
            pts = [(int(x * s), int(y * s)) for x, y in clicks]
            for i, p in enumerate(pts):
                cv2.circle(out, p, 7, CORNER_COLORS[i], -1)
                cv2.circle(out, p, 9, (255, 255, 255), 2)
                if i:
                    cv2.line(out, pts[i - 1], p, (0, 255, 0), 2)
            if len(pts) == 4:
                cv2.line(out, pts[3], pts[0], (0, 255, 0), 2)
            msg = f"REDRAW: click corner {min(len(clicks) + 1, 4)}/4 (TL,TR,BR,BL)  Enter=save  Z=undo  Esc=cancel"
        elif d.get("corners") is not None:
            c = d.get("conf", 0)
            color = (0, 200, 0) if c >= 0.85 else (0, 200, 255) if c >= 0.5 else (0, 0, 255)
            pts = (np.array(d["corners"]) * s).astype(np.int32)
            cv2.polylines(out, [pts], True, color, 3)
            cv2.putText(out, f"{c:.2f}", tuple(pts[0] + [0, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            msg = "Enter=accept  N=no auction card  R=redraw  D=discard  B=back  Q=quit"
        else:
            msg = "Draft: NO CARD.  Enter=confirm negative  R=draw box  D=discard  B=back  Q=quit"
        # The bar is wider than a portrait frame; centre the frame under it (on_mouse subtracts dx and BAR_H).
        width = max(out.shape[1], BAR_W)
        view["dx"] = (width - out.shape[1]) // 2
        canvas = np.full((BAR_H + out.shape[0], width, 3), 30, np.uint8)
        canvas[BAR_H:, view["dx"]:view["dx"] + out.shape[1]] = out
        head = f"[{idx + 1}/{total}] {frame}" + ("   TEST SET: check every frame" if args.test else "")
        cv2.putText(canvas, head, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(canvas, msg, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 1)
        cv2.imshow(WIN, canvas)

    i = 0
    while 0 <= i < len(queue):
        frame = queue[i]
        img = cv2.imread(str(args.frames / frame))
        if img is None:
            session.discard(frame)
            i += 1
            continue
        clicks.clear()
        mouse_state["drawing"] = False
        decided = False
        while not decided:
            render(img, frame, i, len(queue))
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            ch = chr(key).lower() if key < 128 else ""
            if mouse_state["drawing"]:
                if key in (13, 10) and len(clicks) == 4:
                    session.redraw(frame, clicks)
                    decided = True
                elif ch == "z" and clicks:
                    clicks.pop()
                elif key == 27:
                    clicks.clear()
                    mouse_state["drawing"] = False
                continue
            if key in (13, 10, 32):
                session.accept(frame)
                decided = True
            elif ch == "n":
                session.negative(frame)
                decided = True
            elif ch == "r":
                mouse_state["drawing"] = True
            elif ch == "d":
                session.discard(frame)
                decided = True
            elif ch == "b":
                prev = session.back()
                if prev in queue:
                    i = queue.index(prev) - 1
                    decided = True
            elif ch == "q" or key == 27:
                i = len(queue)
                break
        i += 1
    cv2.destroyAllWindows()
    print(f"  Saved to {labels_dir}. Counts: {session.counts()}")


if __name__ == "__main__":
    main()
