"""
PokéScanner — Offline replay of the live loop's recognition steps (before vs after the fast path)

Runs the scanner's per-frame work (detect → CLIP crop → FAISS → [full frame] → [card-number OCR])
on saved stream frames, once the old way (always full frame + OCR, original preprocessing) and
once with the fast path from configs/settings.json "latency". Reports per-stage medians, the
per-frame total (median / p95) and whether the top-1 card is the same both ways.

This is not the end-to-end number: capture and the overlay's paint are only in
`py main.py --log-latency` on a live stream. It isolates the recognition work the fast path changes.

Usage:
  py scripts/eval/replay_latency.py                                   # frozen card val split (positives)
  py scripts/eval/replay_latency.py --frames data/test_unseen/frames  # any folder of frames
"""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")


def pct(values, q):
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser(description="Offline before/after replay of the live loop's recognition steps")
    ap.add_argument("--frames", type=Path, default=PROJECT_ROOT / "data" / "train_frames")
    ap.add_argument("--split", type=Path, default=PROJECT_ROOT / "configs" / "splits" / "card_detector_val.txt",
                    help="List of frames to use (positives only); pass 'none' to use every frame in --frames")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "replay_latency.json")
    args = ap.parse_args()

    import cv2
    import torch
    import easyocr
    from pokescanner.app.startup import load_settings
    from pokescanner.recognition.clip_encoder import CLIPEncoder
    from pokescanner.recognition.faiss_search import FAISSSearch
    from pokescanner.detection.card_detector import CardDetector
    from pokescanner.pricing.price_db import PriceDB

    settings = load_settings()
    rc, lat = settings.get("recognition", {}), settings.get("latency", {})
    skip_above = float(lat.get("skip_full_frame_above", 0.70))
    ocr_below = float(lat.get("ocr_margin_below", 0.0))
    old_enc = CLIPEncoder(model_name=rc.get("clip_model", "ViT-H-14"), pretrained=rc.get("clip_pretrained", "laion2b_s32b_b79k"))
    new_enc = old_enc.__class__.__new__(old_enc.__class__)
    new_enc.__dict__.update(old_enc.__dict__)  # same model weights, fast preprocessing on
    new_enc.fast_resize = bool(lat.get("fast_resize", True))
    search = FAISSSearch(use_gpu=False)
    det = CardDetector(yolo_model_path=PROJECT_ROOT / "models" / "card_detector.pt")
    db = PriceDB()
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    if str(args.split).lower() == "none":
        frames = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
    else:
        names = [ln.split("\t") for ln in args.split.read_text().splitlines() if ln and not ln.startswith("#")]
        frames = [args.frames / n for n, kind in names if kind.strip() == "positive"]

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def run(frame, enc, fast):
        st = {}
        t = time.perf_counter()
        d = det.detect(frame)
        sync()
        st["detect"] = time.perf_counter() - t
        best, used = None, "FULL"
        crop = d[0].cropped if d and d[0].cropped is not None else None
        if crop is not None:
            t = time.perf_counter()
            e = enc.encode(crop)
            st["encode_crop"] = time.perf_counter() - t
            t = time.perf_counter()
            m = search.search(e, top_k=5)
            st["search_crop"] = time.perf_counter() - t
            if m[0].score >= 0.55:
                best, used = m, "CROP"
        if not fast or best is None or best[0].score < skip_above:
            t = time.perf_counter()
            e = enc.encode(frame)
            st["encode_full"] = time.perf_counter() - t
            t = time.perf_counter()
            mf = search.search(e, top_k=5)
            st["search_full"] = time.perf_counter() - t
            if best is None or mf[0].score > best[0].score:
                best, used = mf, "FULL"
        margin = best[0].score - best[1].score if len(best) > 1 else 1.0
        if crop is not None and (not fast or margin < ocr_below):
            t = time.perf_counter()
            h, w = crop.shape[:2]
            txt = " ".join(x for _, x, _ in reader.readtext(crop[int(h * 0.75):, :int(w * 0.40)]))
            st["ocr"] = time.perf_counter() - t
            mm = re.search(r'(\d{1,4})\s*/\s*(\d{1,4})', txt)
            if mm:
                num = mm.group(1).lstrip('0') or '0'
                for i, c in enumerate(best):
                    ci = db.lookup(c.card_id)
                    if ci and (ci.local_id.lstrip('0') or '0') == num:
                        if i:
                            best.insert(0, best.pop(i))
                        break
        return {k: v * 1000 for k, v in st.items()}, best[0].card_id, used

    for f in frames[:3]:                       # warm-up (CUDA, TensorRT, EasyOCR)
        img = cv2.imread(str(f))
        run(img, old_enc, False)
        run(img, new_enc, True)

    res = {"old": [], "new": []}
    same = 0
    for f in frames:
        img = cv2.imread(str(f))
        if img is None:
            continue
        so, ido, _ = run(img, old_enc, False)
        sn, idn, usedn = run(img, new_enc, True)
        res["old"].append(so)
        res["new"].append(sn)
        same += ido == idn
    n = len(res["old"])

    def report(name, rows):
        totals = [sum(r.values()) for r in rows]
        stages = sorted({k for r in rows for k in r})
        print(f"\n  {name}: per-frame total median {statistics.median(totals):.1f} ms, p95 {pct(totals, 95):.1f} ms")
        for s in stages:
            vals = [r[s] for r in rows if s in r]
            print(f"    {s:12s} ran on {len(vals):>3}/{len(rows)} frames, median {statistics.median(vals):6.1f} ms")
        return {"median_total_ms": statistics.median(totals), "p95_total_ms": pct(totals, 95),
                "stages": {s: {"runs": len([r for r in rows if s in r]),
                               "median_ms": statistics.median([r[s] for r in rows if s in r])} for s in stages}}

    print(f"\n  Replay on {n} frames from {args.frames.name} (skip_full_frame_above={skip_above}, ocr_margin_below={ocr_below})")
    out = {"frames": n, "settings": lat, "old": report("Before (always full frame + OCR)", res["old"]),
           "new": report("After (fast path)", res["new"]), "same_top1": same}
    print(f"\n  Same top-1 card both ways: {same}/{n}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
