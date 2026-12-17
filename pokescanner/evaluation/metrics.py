"""Detection metrics for oriented boxes. Pure Python: no GPU, no OpenCV.

A box is its 4 (x, y) corners in order around the box, as in our YOLO-OBB label
files or Ultralytics `result.obb.xyxyxyxy`. Use one unit (pixels or normalized)
for predictions and labels; IoU does not depend on scale.
"""
import math


def _area(poly):
    """Signed shoelace area, positive when the corners run counter-clockwise."""
    return 0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]))


def _ccw(box):
    poly = [(float(x), float(y)) for x, y in box]
    return poly if _area(poly) >= 0 else poly[::-1]


def _clip(subject, clipper):
    """Part of convex polygon `subject` inside convex counter-clockwise `clipper` (Sutherland-Hodgman)."""
    out = subject
    for (ax, ay), (bx, by) in zip(clipper, clipper[1:] + clipper[:1]):
        if not out:
            break
        inp, out = out, []
        for p, q in zip(inp, inp[1:] + inp[:1]):
            sp = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)  # >= 0: p is inside this edge
            sq = (bx - ax) * (q[1] - ay) - (by - ay) * (q[0] - ax)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def obb_iou(a, b):
    """Intersection over union of two oriented boxes given as 4 corners each."""
    a, b = _ccw(a), _ccw(b)
    inter = _clip(a, b)
    inter_area = abs(_area(inter)) if len(inter) >= 3 else 0.0
    union = abs(_area(a)) + abs(_area(b)) - inter_area
    return inter_area / union if union > 0 else 0.0


def match(preds, gts, iou_thr=0.5):
    """Number of true positives: greedy one-to-one matching, highest confidence first.

    preds: list of (corners, conf). gts: list of corners.
    """
    used = set()
    tp = 0
    for corners, _ in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = None, iou_thr
        for j, gt in enumerate(gts):
            if j in used:
                continue
            iou = obb_iou(corners, gt)
            if iou >= best_iou:
                best, best_iou = j, iou
        if best is not None:
            used.add(best)
            tp += 1
    return tp


def wilson(k, n, z=1.96):
    """Wilson score interval (95% by default) for k out of n. (None, None) when n == 0."""
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(k, n):
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def evaluate(frames, iou_thr=0.5):
    """Precision, recall, miss rate and false-alarm rate, each with a 95% Wilson interval.

    frames: one (preds, gts) per frame, preds = [(corners, conf)], gts = [corners].
    A frame with no ground truth is a negative frame.
    Miss rate: positive frames where no prediction matches. False-alarm rate:
    negative frames with any prediction.
    """
    tp = n_pred = n_gt = 0
    pos = misses = neg = false_alarms = 0
    for preds, gts in frames:
        t = match(preds, gts, iou_thr)
        tp += t
        n_pred += len(preds)
        n_gt += len(gts)
        if len(gts):
            pos += 1
            misses += t == 0
        else:
            neg += 1
            false_alarms += len(preds) > 0
    return {
        "precision": _rate(tp, n_pred),
        "recall": _rate(tp, n_gt),
        "miss_rate": _rate(misses, pos),
        "false_alarm_rate": _rate(false_alarms, neg),
    }
