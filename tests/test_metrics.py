"""Oriented-box IoU, matching, rates and Wilson intervals. No GPU, no data, no OpenCV."""
import math

import pytest

from pokescanner.evaluation.metrics import evaluate, match, obb_iou, wilson

SQUARE = [(0, 0), (2, 0), (2, 2), (0, 2)]
SHIFTED = [(1, 0), (3, 0), (3, 2), (1, 2)]   # overlaps SQUARE by half its width
FAR = [(10, 10), (12, 10), (12, 12), (10, 12)]
r = math.sqrt(2)
DIAMOND = [(1 + r, 1), (1, 1 + r), (1 - r, 1), (1, 1 - r)]  # SQUARE rotated 45 degrees about its centre


@pytest.mark.parametrize("a, b, expected", [
    (SQUARE, SQUARE, 1.0),
    (SQUARE, FAR, 0.0),
    (SQUARE, SHIFTED, 1 / 3),                                  # 2 / (4 + 4 - 2)
    (SQUARE, DIAMOND, 1 / math.sqrt(2)),                       # regular octagon overlap
    (SQUARE, [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)], 0.25),  # box inside box
    (SQUARE, [(2, 0), (4, 0), (4, 2), (2, 2)], 0.0),           # touching edge only
    (SQUARE, SQUARE[::-1], 1.0),                               # clockwise corner order
    (SQUARE, SQUARE[2:] + SQUARE[:2], 1.0),                    # different starting corner
])
def test_obb_iou(a, b, expected):
    assert obb_iou(a, b) == pytest.approx(expected, abs=1e-9)
    assert obb_iou(b, a) == pytest.approx(expected, abs=1e-9)


def test_match_one_to_one():
    # two predictions on one ground-truth box: only one counts
    assert match([(SQUARE, 0.9), (SQUARE, 0.8)], [SQUARE]) == 1


def test_match_iou_threshold():
    assert match([(SHIFTED, 0.9)], [SQUARE]) == 0               # IoU 1/3 < 0.5
    assert match([(SHIFTED, 0.9)], [SQUARE], iou_thr=0.3) == 1


def test_match_highest_confidence_first():
    # X overlaps both ground truths; Y only the first. Whoever goes first takes the first box.
    def rect(a, b):
        return [(a, 0), (b, 0), (b, 2), (a, 2)]
    g1, g2, x, y = rect(0, 2), rect(0.8, 2.8), rect(0.3, 2.3), rect(0, 2)
    assert match([(x, 0.9), (y, 0.4)], [g1, g2]) == 1   # X takes g1, Y's 0.43 with g2 is too low
    assert match([(x, 0.4), (y, 0.9)], [g1, g2]) == 2   # Y takes g1, X falls back to g2 (0.60)
    assert match([], [SQUARE]) == 0
    assert match([(SQUARE, 0.9)], []) == 0


def test_match_threshold_is_inclusive():
    half = [(0, 0), (2, 0), (2, 1), (0, 1)]
    assert obb_iou(SQUARE, half) == 0.5
    assert match([(half, 0.9)], [SQUARE]) == 1


def test_evaluate_accepts_numpy_arrays():
    np = pytest.importorskip("numpy")
    m = evaluate([(np.zeros((0, 4, 2)), np.array([SQUARE], dtype=float)),
                  ([(np.array(SQUARE, dtype=np.float32), 0.8)], np.zeros((0, 4, 2)))])
    assert m["miss_rate"]["k"] == 1 and m["false_alarm_rate"]["k"] == 1


def test_evaluate_counts():
    frames = [
        ([(SQUARE, 0.9)], [SQUARE]),   # positive, hit
        ([(FAR, 0.9)], [SQUARE]),      # positive, miss + one false positive box
        ([(SQUARE, 0.7)], []),         # negative with a prediction: false alarm
        ([], []),                      # negative, clean
    ]
    m = evaluate(frames)
    assert (m["precision"]["k"], m["precision"]["n"]) == (1, 3)
    assert (m["recall"]["k"], m["recall"]["n"]) == (1, 2)
    assert (m["miss_rate"]["k"], m["miss_rate"]["n"]) == (1, 2)
    assert (m["false_alarm_rate"]["k"], m["false_alarm_rate"]["n"]) == (1, 2)
    assert m["miss_rate"]["rate"] == 0.5


def test_evaluate_no_predictions():
    m = evaluate([([], [SQUARE])])
    assert m["precision"]["rate"] is None and m["precision"]["ci95"] == (None, None)
    assert m["miss_rate"]["rate"] == 1.0


@pytest.mark.parametrize("k, n, lo, hi", [
    (0, 10, 0.0, 0.2775),
    (5, 10, 0.2366, 0.7634),
    (10, 10, 0.7225, 1.0),
    (1, 41, 0.0043, 0.1259),
])
def test_wilson_known_values(k, n, lo, hi):
    got_lo, got_hi = wilson(k, n)
    assert got_lo == pytest.approx(lo, abs=1e-4)
    assert got_hi == pytest.approx(hi, abs=1e-4)


def test_wilson_empty():
    assert wilson(0, 0) == (None, None)
