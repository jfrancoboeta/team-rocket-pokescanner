"""
PokéScanner — 4-Corner Frame Annotator

Click the 4 corners of the AUCTION CARD in order:
  1. Top-Left  2. Top-Right  3. Bottom-Right  4. Bottom-Left

Saves YOLO-OBB format labels for training oriented bounding boxes.

Usage:
  py scripts/training/annotate_frames.py

Controls:
  Click      = Place corner point (4 total)
  ENTER      = Confirm and go to next frame
  R          = Redo (clear all points)
  S          = Skip (no card visible)
  Z          = Undo last point
  Q/ESC      = Quit (progress saved)
"""

import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRAMES_DIR = PROJECT_ROOT / "data" / "train_frames"
LABELS_DIR = PROJECT_ROOT / "data" / "train_labels"

# State
corners = []
current_frame = None
display_frame = None
scale = 1.0

CORNER_NAMES = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
CORNER_COLORS = [(0, 255, 0), (255, 255, 0), (0, 165, 255), (255, 0, 255)]


def redraw():
    global display_frame
    display_frame = current_frame.copy()

    # Draw placed corners and lines
    for i, pt in enumerate(corners):
        color = CORNER_COLORS[i]
        cv2.circle(display_frame, pt, 6, color, -1)
        cv2.circle(display_frame, pt, 8, (255, 255, 255), 2)
        cv2.putText(display_frame, f"{i+1}", (pt[0] + 10, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw line to previous corner
        if i > 0:
            cv2.line(display_frame, corners[i-1], pt, (0, 255, 0), 2)

    # Close the polygon if all 4 corners placed
    if len(corners) == 4:
        cv2.line(display_frame, corners[3], corners[0], (0, 255, 0), 2)
        # Fill with semi-transparent green
        overlay = display_frame.copy()
        pts = np.array(corners, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        cv2.addWeighted(overlay, 0.15, display_frame, 0.85, 0, display_frame)

    # Instructions
    if len(corners) < 4:
        next_corner = CORNER_NAMES[len(corners)]
        color = CORNER_COLORS[len(corners)]
        cv2.putText(display_frame, f"Click: {next_corner} ({len(corners)+1}/4)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    else:
        cv2.putText(display_frame, "ENTER=confirm  R=redo  Z=undo",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def on_click(event, x, y, flags, param):
    global corners
    if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
        corners.append((x, y))
        redraw()


def main():
    global corners, current_frame, display_frame, scale

    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    frames = sorted(FRAMES_DIR.glob("*.jpg"))
    if not frames:
        print(f"\n  No frames in {FRAMES_DIR}")
        print(f"  Run: py scripts/training/collect_frames.py\n")
        return

    # Skip already annotated
    annotated = set()
    for f in LABELS_DIR.glob("*.txt"):
        if f.stem != "_skipped":
            annotated.add(f.stem)

    skip_file = LABELS_DIR / "_skipped.txt"
    if skip_file.exists():
        for line in skip_file.read_text().splitlines():
            if line.strip():
                annotated.add(line.strip())

    remaining = [f for f in frames if f.stem not in annotated]
    total = len(frames)
    done = len(annotated)

    print()
    print("╔════════════════════════════════════════════╗")
    print("║  4-Corner Annotator                         ║")
    print("║  Click card corners: TL → TR → BR → BL      ║")
    print("╚════════════════════════════════════════════╝")
    print()
    print(f"  Total frames:  {total}")
    print(f"  Already done:  {done}")
    print(f"  Remaining:     {len(remaining)}")
    print()
    print("  Click the 4 corners of the HELD CARD:")
    print("    1. Top-Left    2. Top-Right")
    print("    3. Bottom-Right  4. Bottom-Left")
    print()
    print("  ENTER = confirm  R = redo  Z = undo  S = skip  Q = quit")
    print()

    if not remaining:
        print("  All frames annotated!")
        print(f"  Next: py scripts/training/retrain_yolo.py")
        return

    cv2.namedWindow("Annotate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Annotate", on_click)

    annotated_count = done

    for frame_path in remaining:
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        h, w = img.shape[:2]

        # Scale for display
        max_dim = 900
        scale = min(max_dim / w, max_dim / h, 1.0)
        if scale < 1.0:
            display_img = cv2.resize(img, (int(w * scale), int(h * scale)))
        else:
            display_img = img.copy()
            scale = 1.0

        current_frame = display_img.copy()
        corners = []
        redraw()

        while True:
            cv2.imshow("Annotate", display_frame)
            key = cv2.waitKey(30) & 0xFF

            if key == 13 or key == 10:  # ENTER
                if len(corners) == 4:
                    # Convert to original image coordinates and normalize
                    pts_norm = []
                    for (px, py) in corners:
                        ox = (px / scale) / w
                        oy = (py / scale) / h
                        ox = max(0.0, min(1.0, ox))
                        oy = max(0.0, min(1.0, oy))
                        pts_norm.extend([ox, oy])

                    # Save YOLO OBB format: class x1 y1 x2 y2 x3 y3 x4 y4
                    label_path = LABELS_DIR / f"{frame_path.stem}.txt"
                    coords = " ".join(f"{v:.6f}" for v in pts_norm)
                    label_path.write_text(f"0 {coords}\n")

                    annotated_count += 1
                    print(f"  ✓ [{annotated_count}/{total}] {frame_path.name}")
                    break
                else:
                    # Not enough corners
                    tmp = current_frame.copy()
                    cv2.putText(tmp, f"Need 4 corners! ({len(corners)}/4)",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    display_frame = tmp

            elif key == ord('z'):  # Undo last
                if corners:
                    corners.pop()
                    redraw()

            elif key == ord('r'):  # Redo all
                corners = []
                current_frame = display_img.copy()
                redraw()

            elif key == ord('s'):  # Skip
                with open(skip_file, "a") as f:
                    f.write(f"{frame_path.stem}\n")
                annotated_count += 1
                print(f"  ⊘ [{annotated_count}/{total}] {frame_path.name} (skipped)")
                break

            elif key == ord('q') or key == 27:  # Quit
                print(f"\n  Progress saved: {annotated_count}/{total}")
                print(f"  Resume: py scripts/training/annotate_frames.py")
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print(f"\n  ✓ All {total} frames annotated!")
    print(f"  Labels: {LABELS_DIR}")
    print(f"\n  Next: py scripts/training/retrain_yolo.py")


if __name__ == "__main__":
    main()