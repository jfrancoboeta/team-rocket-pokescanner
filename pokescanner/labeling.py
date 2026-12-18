"""Helpers for building detector training data at scale.

Used by scripts/training/auto_capture.py (capture many frames, skip duplicates),
prelabel.py (draft boxes with the current detector) and review_labels.py (confirm
or fix each draft). Only numpy/OpenCV, so everything here is unit-testable.

Label format = YOLO-OBB, same as annotate_frames.py: one line per card,
"0 x1 y1 x2 y2 x3 y3 x4 y4", corners normalised to 0–1 and ordered
top-left, top-right, bottom-right, bottom-left. An empty file = negative frame.
"""
import json
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ── Duplicate and junk detection ──────────────────────────────────────────────

def dhash(image: np.ndarray, size: int = 8) -> int:
    """64-bit difference hash: near-identical frames give near-identical hashes."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def is_blank(image: np.ndarray, min_mean: float = 12.0, min_std: float = 6.0) -> bool:
    """Black screen, loading spinner on black, or a flat colour: not worth saving."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(gray.mean()) < min_mean or float(gray.std()) < min_std


class Deduper:
    """Per-source memory of recently saved frames.

    A frame is new if its hash differs by more than `threshold` bits from each of
    the last `memory` frames saved from the same source, so a card held still, or a
    stream flicking between two shots, is saved once rather than every interval.
    """

    def __init__(self, threshold: int = 10, memory: int = 30):
        self.threshold = threshold
        self.memory = memory
        self._seen: dict = {}

    def is_new(self, source: str, h: int) -> bool:
        recent = self._seen.setdefault(source, deque(maxlen=self.memory))
        if any(hamming(h, old) <= self.threshold for old in recent):
            return False
        recent.append(h)
        return True


# ── Corners and label files ───────────────────────────────────────────────────

def order_corners(pts) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    by_y = pts[np.argsort(pts[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def to_label_line(corners_px, width: int, height: int) -> str:
    """Pixel corners → one YOLO-OBB label line (class 0, normalised, ordered)."""
    c = order_corners(corners_px)
    c[:, 0] = np.clip(c[:, 0] / width, 0, 1)
    c[:, 1] = np.clip(c[:, 1] / height, 0, 1)
    return "0 " + " ".join(f"{v:.6f}" for v in c.flatten())


def parse_label_line(line: str, width: int, height: int) -> np.ndarray:
    """One YOLO-OBB label line → 4×2 pixel corners."""
    vals = [float(v) for v in line.split()[1:9]]
    c = np.array(vals, dtype=np.float32).reshape(4, 2)
    c[:, 0] *= width
    c[:, 1] *= height
    return c


def write_label(path: Path, lines: list) -> None:
    """Write a label file; an empty list writes an empty file (a negative frame)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


# ── Review session (the decisions behind review_labels.py) ────────────────────

class ReviewSession:
    """Turns draft boxes into confirmed labels, one frame at a time.

    drafts: {frame_name: {"corners": [[x, y] × 4] in pixels, "conf": float, "size": [w, h]}
             or {"corners": None, "size": [w, h]} when the detector found nothing}.
    Decisions are written immediately and kept in progress.json, so a session can be
    stopped and resumed, and `back()` undoes the last one.
    """

    def __init__(self, drafts: dict, labels_dir: Path, progress_path: Optional[Path] = None):
        self.drafts = drafts
        self.labels_dir = Path(labels_dir)
        self.progress_path = Path(progress_path) if progress_path else self.labels_dir / "_progress.json"
        self.done: dict = {}
        if self.progress_path.exists():
            self.done = json.loads(self.progress_path.read_text(encoding="utf-8"))
        self.order = sorted(drafts)
        self.history: list = []

    # queue
    def pending(self) -> list:
        return [f for f in self.order if f not in self.done]

    def counts(self) -> dict:
        out = {"total": len(self.order), "reviewed": len(self.done)}
        for v in self.done.values():
            out[v] = out.get(v, 0) + 1
        return out

    # decisions
    def accept(self, frame: str, decision: str = "accepted") -> None:
        """Keep the draft as it is (a box, or a negative when the draft had none)."""
        d = self.drafts[frame]
        if d.get("corners") is None:
            self._decide(frame, [], "negative")
        else:
            w, h = d["size"]
            self._decide(frame, [to_label_line(d["corners"], w, h)], decision)

    def negative(self, frame: str) -> None:
        self._decide(frame, [], "negative")

    def redraw(self, frame: str, corners_px) -> None:
        w, h = self.drafts[frame]["size"]
        self._decide(frame, [to_label_line(corners_px, w, h)], "redrawn")

    def discard(self, frame: str) -> None:
        """Junk frame (menu, transition, unclear): no label, excluded from the dataset."""
        path = self._label_path(frame)
        if path.exists():
            path.unlink()
        self._record(frame, "discarded")

    def back(self) -> Optional[str]:
        """Undo the most recent decision; returns that frame so it can be shown again."""
        if not self.history:
            return None
        frame = self.history.pop()
        self.done.pop(frame, None)
        path = self._label_path(frame)
        if path.exists():
            path.unlink()
        self._save()
        return frame

    def auto_accept(self, min_conf: float) -> int:
        """Accept every pending draft whose box confidence is ≥ min_conf. Training data only."""
        n = 0
        for f in self.pending():
            d = self.drafts[f]
            if d.get("corners") is not None and d.get("conf", 0) >= min_conf:
                self.accept(f, decision="auto")
                n += 1
        return n

    # internals
    def _label_path(self, frame: str) -> Path:
        return self.labels_dir / (Path(frame).stem + ".txt")

    def _decide(self, frame: str, lines: list, decision: str) -> None:
        write_label(self._label_path(frame), lines)
        self._record(frame, decision)

    def _record(self, frame: str, decision: str) -> None:
        self.done[frame] = decision
        self.history.append(frame)
        self._save()

    def _save(self) -> None:
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_path.write_text(json.dumps(self.done, indent=0), encoding="utf-8")
