"""
PokéScanner — Slab pipeline accuracy against hand-read labels (#10)

For each frame in configs/splits/slab_truth.csv this runs the scanner's slab decision on one
frame (pokescanner/app/scanner.py, _do_slab_pass and _bg_slab_ocr): slab YOLO (conf 0.52) -> best
label box, kept only if it is a landscape strip -> CLIP -> slab FAISS top-3 (score >= 0.45) ->
score vote with the scanner's colour check -> company and label type if the winner scores
>= 0.585, otherwise company unknown ("?") -> SlabOCR + SlabPriceLookup grade, parsed with the
company only when it is known. The live scanner averages the vote over 3 frames and also gates
on blur, motion and the card's position; those need a video stream or the card detector and are
not applied here.

Reported separately for frames in configs/splits/slab_detector_val.txt (unseen in training) and
the rest (training frames): label found, company, label type and grade accuracy, "no grade
returned" rate, each with a 95% Wilson interval, and median OCR time. A field marked
`unreadable` in the CSV is left out of that field's accuracy. Slabs from graders the scanner
has no reference labels for (company not in data/slab_manifest.json, label_type `n/a`) are left
out of company and label-type accuracy and counted separately; their grade is still scored.

Usage:
  py scripts/eval/evaluate_slabs.py

Writes results/slab_accuracy.json and results/slab_accuracy.md.
"""

import csv
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from pokescanner.evaluation.metrics import rate  # noqa: E402

TRUTH = PROJECT_ROOT / "configs" / "splits" / "slab_truth.csv"
VAL_SPLIT = PROJECT_ROOT / "configs" / "splits" / "slab_detector_val.txt"
FRAMES = PROJECT_ROOT / "data" / "slab_training" / "frames"
SLAB_CONF = 0.52        # scanner.py _do_slab_pass
FAISS_MIN = 0.45        # scanner.py: matches below this are not counted
CONFIDENT = 0.585       # scanner.py: below this the company is shown as "?"
SUPPORTED = {v["company"] for v in json.loads((PROJECT_ROOT / "data" / "slab_manifest.json").read_text()).values()}


def color_vote_factor(crop, company: str, label_type: str) -> float:
    """Copy of scanner.py _color_vote_factor (a closure there, so it cannot be imported)."""
    if crop is None or crop.size == 0:
        return 1.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    total = crop.shape[0] * crop.shape[1]
    if company == "CGC":
        if label_type == "pristine_10":
            gold = cv2.inRange(hsv, np.array([15, 80, 120], dtype=np.uint8), np.array([38, 255, 255], dtype=np.uint8))
            return 1.05 if float(gold.sum()) / (255.0 * total) > 0.04 else 0.80
        if label_type == "modern":
            r1 = cv2.inRange(hsv, np.array([0, 100, 80], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8))
            r2 = cv2.inRange(hsv, np.array([165, 100, 80], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
            return 1.05 if float(r1.sum() + r2.sum()) / (255.0 * total) > 0.03 else 0.90
    if company == "BGS" and label_type == "black_label_10":
        dark = float((hsv[:, :, 2] < 50).sum()) / total
        return 1.05 if dark > 0.35 else 0.85
    return 1.0


class SlabPipeline:
    def __init__(self):
        import torch
        from ultralytics import YOLO
        from pokescanner.pricing.slab_prices import SlabPriceLookup
        from pokescanner.recognition.clip_encoder import CLIPEncoder
        from pokescanner.recognition.slab_faiss_search import SlabFAISSSearch
        from pokescanner.recognition.slab_ocr import SlabOCR
        self.detector = YOLO(str(PROJECT_ROOT / "models" / "slab_detector.pt"), task="obb")
        self.encoder = CLIPEncoder(model_name="ViT-H-14", pretrained="laion2b_s32b_b79k")
        if not torch.cuda.is_available():
            import faiss  # some faiss-cpu builds report a GPU they cannot use; the slab index is tiny
            faiss.get_num_gpus = lambda: 0
        self.searcher = SlabFAISSSearch()
        self.lookup = SlabPriceLookup()
        self.ocr = SlabOCR(device="cuda" if torch.cuda.is_available() else "cpu")

    def run(self, frame) -> dict:
        out = {"found": False, "company": None, "label_type": None, "grade": None, "ocr_ms": None,
               "top1": None, "top1_score": None, "vote_conf": None}
        res = self.detector(frame, conf=SLAB_CONF, verbose=False)
        obb = res[0].obb if res and res[0].obb is not None else None
        if obb is None or len(obb) == 0:
            return out
        pts = obb.xyxyxyxy[obb.conf.argmax()].cpu().numpy().astype(int)
        sx, sy = max(0, pts[:, 0].min()), max(0, pts[:, 1].min())
        ex, ey = min(frame.shape[1], pts[:, 0].max()), min(frame.shape[0], pts[:, 1].max())
        if ex - sx <= 10 or ey - sy <= 10 or ex - sx < (ey - sy) * 1.5:  # labels are landscape strips
            return out
        out["found"] = True
        crop = frame[sy:ey, sx:ex]
        matches = self.searcher.search(self.encoder.encode(crop), top_k=3)
        if not matches:
            return out
        out["top1"] = f"{matches[0].company}/{matches[0].label_type}"
        out["top1_score"] = float(matches[0].score)
        if matches[0].score < FAISS_MIN:
            return out
        vote = {}
        for m in matches:
            if m.score >= FAISS_MIN:
                vote[(m.company, m.label_type)] = vote.get((m.company, m.label_type), 0.0) + m.score
        vote = {k: v * color_vote_factor(crop, *k) for k, v in vote.items()}
        winner = max(vote, key=vote.get)
        conf = next(m.score for m in matches if (m.company, m.label_type) == winner)
        out["vote_conf"] = float(conf)
        if conf >= CONFIDENT:
            co, lt = winner
            out["company"], out["label_type"] = co, lt
        else:  # scanner shows "?" and runs OCR without a company, with the top-1 label type
            co, lt = None, matches[0].label_type
        if lt == "pristine_10":
            grade = "10P"
        elif lt == "black_label_10":
            grade = "10B"
        else:
            t0 = time.perf_counter()
            txt = self.ocr.read(crop)
            sp = self.lookup.detect_special_grade(txt, co) if co else None
            grade = sp or self.lookup.detect_grade(txt, company=co)
            if grade is None:
                focused, _ = self.ocr.read_sparse(crop)
                if focused:
                    grade = self.lookup.detect_grade(focused, company=co)
            out["ocr_ms"] = (time.perf_counter() - t0) * 1000  # only frames that ran OCR
        out["grade"] = grade
        return out


def summarize(rows: list[dict]) -> dict:
    def acc(field):
        scored = [r for r in rows if r["truth"][field] != "unreadable"
                  and (field == "grade" or r["truth"]["company"] in SUPPORTED | {"unreadable"})]
        return rate(sum(r["pred"][field] == r["truth"][field] for r in scored), len(scored))
    ocr = [r["pred"]["ocr_ms"] for r in rows if r["pred"]["ocr_ms"] is not None]
    return {
        "n": len(rows),
        "unsupported_grader": sum(r["truth"]["company"] not in SUPPORTED | {"unreadable"} for r in rows),
        "label_found": rate(sum(r["pred"]["found"] for r in rows), len(rows)),
        "company": acc("company"),
        "label_type": acc("label_type"),
        "grade": acc("grade"),
        "no_grade": rate(sum(r["pred"]["grade"] is None for r in rows), len(rows)),
        "ocr_ms_median": statistics.median(ocr) if ocr else None,
    }


def fmt(r: dict) -> str:
    if r["rate"] is None:
        return f"n/a (0/{r['n']})"
    lo, hi = r["ci95"]
    return f"{r['rate']:.1%} ({r['k']}/{r['n']}) [{lo:.1%}, {hi:.1%}]"


def markdown(groups: dict) -> str:
    names = [g for g in groups if groups[g]["n"]]
    out = ["# Slab pipeline accuracy", "",
           "Hand-read labels in `configs/splits/slab_truth.csv`. One frame at a time: slab YOLO conf 0.52, "
           "slab FAISS vote, company only if confidence >= 0.585, SlabOCR grade. Rate (k/n) [95% Wilson interval].", "",
           "| Metric | " + " | ".join(f"{g} ({groups[g]['n']} frames)" for g in names) + " |",
           "|---|" + "---|" * len(names)]
    for key, label in (("label_found", "label found"), ("company", "company correct"),
                       ("label_type", "label type correct"), ("grade", "grade correct"),
                       ("no_grade", "no grade returned")):
        out.append(f"| {label} | " + " | ".join(fmt(groups[g][key]) for g in names) + " |")
    out.append("| graders the scanner does not support | " + " | ".join(
        str(groups[g]["unsupported_grader"]) for g in names) + " |")
    out.append("| OCR time, median | " + " | ".join(
        "n/a" if groups[g]["ocr_ms_median"] is None else f"{groups[g]['ocr_ms_median']:.0f} ms" for g in names) + " |")
    return "\n".join(out) + "\n"


def main() -> int:
    val = {ln.split("\t")[0].strip() for ln in VAL_SPLIT.read_text().splitlines()
           if ln.strip() and not ln.startswith("#")}
    with TRUTH.open(newline="") as f:
        truth = list(csv.DictReader(f))
    if not truth:
        sys.exit(f"No rows in {TRUTH}")
    pipe = SlabPipeline()
    rows = []
    for t in truth:
        frame = cv2.imread(str(FRAMES / t["frame"]))
        if frame is None:
            sys.exit(f"Could not read {FRAMES / t['frame']}")
        pred = pipe.run(frame)
        rows.append({"frame": t["frame"], "val": t["frame"] in val, "truth": t, "pred": pred})
        print(f"{t['frame']}: truth {t['company']}/{t['label_type']}/{t['grade']}  "
              f"pred {pred['company']}/{pred['label_type']}/{pred['grade']}")

    groups = {"val": summarize([r for r in rows if r["val"]]),
              "training": summarize([r for r in rows if not r["val"]])}
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "slab_accuracy.json").write_text(json.dumps({"groups": groups, "frames": rows}, indent=2))
    md = markdown(groups)
    (out_dir / "slab_accuracy.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
