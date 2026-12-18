"""Model-assisted labelling helpers and the review tool's guards. No GPU, no data."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from pokescanner.labeling import (  # noqa: E402
    Deduper, ReviewSession, dhash, hamming, is_blank, order_corners,
    parse_label_line, to_label_line,
)

ROOT = Path(__file__).resolve().parents[1]


def frame(seed=0, h=360, w=640):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 255).astype(np.uint8)


def test_dhash_near_duplicates_and_different_frames():
    a = frame(1)
    noisy = np.clip(a.astype(int) + np.random.default_rng(2).integers(-4, 5, a.shape), 0, 255).astype(np.uint8)
    assert hamming(dhash(a), dhash(noisy)) <= 6
    assert hamming(dhash(a), dhash(frame(3))) > 15


def test_deduper_per_source():
    d = Deduper(threshold=10)
    h = dhash(frame(1))
    assert d.is_new("tile1", h)
    assert not d.is_new("tile1", h)          # same card held still
    assert d.is_new("tile2", h)              # another stream may show the same thing
    assert d.is_new("tile1", dhash(frame(5)))


def test_is_blank():
    assert is_blank(np.zeros((100, 100, 3), np.uint8))
    assert is_blank(np.full((100, 100, 3), 128, np.uint8))   # flat colour
    assert not is_blank(frame(1))


def test_order_corners_any_input_order():
    tl, tr, br, bl = (10, 10), (100, 15), (95, 200), (5, 190)
    got = order_corners([br, tl, bl, tr])
    assert np.allclose(got, [tl, tr, br, bl])


def test_label_line_round_trip():
    corners = np.array([[64, 36], [320, 36], [320, 324], [64, 324]], np.float32)
    line = to_label_line(corners, 640, 360)
    assert line.startswith("0 ") and len(line.split()) == 9
    assert np.allclose(parse_label_line(line, 640, 360), corners, atol=0.01)


def drafts():
    return {
        "a.jpg": {"size": [640, 360], "corners": [[64, 36], [320, 36], [320, 324], [64, 324]], "conf": 0.95},
        "b.jpg": {"size": [640, 360], "corners": [[0, 0], [10, 0], [10, 10], [0, 10]], "conf": 0.30},
        "c.jpg": {"size": [640, 360], "corners": None, "conf": 0.0},
    }


def test_review_decisions_and_resume(tmp_path):
    s = ReviewSession(drafts(), tmp_path)
    s.accept("a.jpg")
    s.negative("b.jpg")
    s.accept("c.jpg")                                    # no draft → confirmed negative
    assert (tmp_path / "a.txt").read_text().startswith("0 ")
    assert (tmp_path / "b.txt").read_text() == ""
    assert s.done["c.jpg"] == "negative" and (tmp_path / "c.txt").read_text() == ""
    assert s.back() == "c.jpg" and not (tmp_path / "c.txt").exists()
    s.redraw("c.jpg", [(10, 10), (60, 10), (60, 80), (10, 80)])
    resumed = ReviewSession(drafts(), tmp_path)           # progress survives a restart
    assert resumed.pending() == []
    assert resumed.counts() == {"total": 3, "reviewed": 3, "accepted": 1, "negative": 1, "redrawn": 1}


def test_discard_and_auto_accept(tmp_path):
    s = ReviewSession(drafts(), tmp_path)
    assert s.auto_accept(0.85) == 1                       # only the 0.95 draft
    assert s.done == {"a.jpg": "auto"}
    s.discard("b.jpg")
    assert not (tmp_path / "b.txt").exists() and s.done["b.jpg"] == "discarded"


def _run_review(tmp_path, *extra):
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "drafts.json").write_text(json.dumps(drafts()))
    return subprocess.run([sys.executable, str(ROOT / "scripts/training/review_labels.py"), str(frames), *extra],
                          capture_output=True, text=True, encoding="utf-8")


def test_review_refuses_auto_accept_on_test_set(tmp_path):
    r = _run_review(tmp_path, "--test", "--auto-accept", "0.8")
    assert r.returncode != 0 and "refused for a test set" in (r.stdout + r.stderr)


def test_review_refuses_exporting_test_set_into_training(tmp_path):
    r = _run_review(tmp_path, "--test", "--export-to-training")
    assert r.returncode != 0 and "Refusing to copy a test set" in (r.stdout + r.stderr)
