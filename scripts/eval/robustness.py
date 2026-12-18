"""
PokéScanner — Recognition robustness test (CLIP + FAISS under image distortions)

Samples catalog card images stratified by language (EN/JP) and card type
(Pokémon/Trainer), applies each distortion in pokescanner.evaluation.robustness,
and checks whether CLIP ViT-H-14 + FAISS still returns the source card.

The undistorted image is itself in the index, so "none" scores ~100% by
construction; the drop under each distortion is the result.

Card types come from TCGCSV product data (fetched once per set, cached in
output/tcgcsv_card_types.json) because the manifest has no card type.

Usage:
  py scripts/eval/robustness.py                    # 125 cards per EN/JP × Pokémon/Trainer cell = 500
  py scripts/eval/robustness.py --per-stratum 25   # quick run
  py scripts/eval/robustness.py --seed 1

Writes results/robustness.csv (one row per image × distortion), results/robustness.md
and results/robustness_examples.jpg (one card under every distortion).
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from pokescanner.evaluation.robustness import (  # noqa: E402
    DISTORTIONS, language_of, markdown_table, product_card_type, rank_of,
    stratified_sample, summarize,
)

DATA = PROJECT_ROOT / "data"
TCGCSV = "https://tcgcsv.com/tcgplayer"


def read_image(path: Path):
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)  # cv2.imread can't open non-ASCII Windows paths
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


class CardTypes:
    """card_id → pokemon/trainer/energy/None, fetched per TCGCSV group and cached on disk."""

    def __init__(self, mapping: dict, cache_path: Path):
        import requests
        self.mapping = mapping
        self.cache_path = cache_path
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "PokeScanner-eval/1.0"
        self.fetched = 0

    def __call__(self, card_id: str):
        m = self.mapping.get(card_id)
        if not m:
            return None
        key = f"{m['categoryId']}/{m['groupId']}"
        if key not in self.cache:
            try:
                r = self.session.get(f"{TCGCSV}/{key}/products", timeout=30)
                r.raise_for_status()
                products = r.json().get("results", [])
            except Exception as e:
                print(f"  ⚠ TCGCSV {key}: {e}")
                return None
            self.cache[key] = {str(p["productId"]): product_card_type(p) for p in products}
            self.fetched += 1
            if self.fetched % 25 == 0:
                self.save()
                print(f"    card types: {self.fetched} sets fetched")
        return self.cache[key].get(str(m["productId"]))

    def save(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache))


def save_examples(img, path: Path, seed: int):
    """One card under every distortion, as a labelled grid (figure for the report)."""
    import cv2
    tiles = []
    for d in DISTORTIONS:
        t = d.apply(img, random.Random(f"{seed}:example:{d.label}"))
        t = cv2.resize(t, (220, int(220 * t.shape[0] / t.shape[1])), interpolation=cv2.INTER_AREA)
        canvas = np.full((330, 240, 3), 255, np.uint8)
        y0 = max(0, (300 - t.shape[0]) // 2)
        canvas[y0:y0 + min(300, t.shape[0]), 10:230] = t[:300]
        cv2.putText(canvas, d.label.replace("σ", "s").replace("°", "deg").replace("×", "x"), (10, 322),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    rows[-1] = np.hstack([rows[-1], np.full((330, rows[0].shape[1] - rows[-1].shape[1], 3), 255, np.uint8)])
    ok, buf = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    path.write_bytes(buf.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--per-stratum", type=int, default=125, help="cards per language × type cell")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()
    args.out = args.out.resolve()

    print("\n  PokéScanner — recognition robustness test\n")

    manifest = json.loads((DATA / "card_manifest.json").read_text(encoding="utf-8"))
    mapping = json.loads((DATA / "prices" / "tcgcsv_mapping.json").read_text(encoding="utf-8"))
    index_ids = json.loads((DATA / "embeddings" / "card_id_index.json").read_text())
    indexed = set(index_ids)

    candidates = [
        cid for cid in indexed
        if language_of(cid) and cid in manifest and cid in mapping
        and manifest[cid].get("image_path") and (PROJECT_ROOT / manifest[cid]["image_path"]).exists()
    ]
    print(f"  Candidates (EN/JP, indexed, image on disk): {len(candidates):,}")

    types = CardTypes(mapping, PROJECT_ROOT / "output" / "tcgcsv_card_types.json")
    cells = stratified_sample(candidates, types, args.per_stratum, seed=args.seed)
    types.save()
    for (lang, t), ids in cells.items():
        print(f"    {lang.upper()} {t:<8} {len(ids):>4}")
    sample = [(cid, lang, t) for (lang, t), ids in cells.items() for cid in ids]

    print("\n  Loading CLIP + FAISS…")
    from pokescanner.app.startup import load_settings
    from pokescanner.recognition.clip_encoder import CLIPEncoder
    from pokescanner.recognition.faiss_search import FAISSSearch
    rec = load_settings().get("recognition", {})
    encoder = CLIPEncoder(model_name=rec.get("clip_model", "ViT-H-14"),
                          pretrained=rec.get("clip_pretrained", "laion2b_s32b_b79k"))
    searcher = FAISSSearch(use_gpu=False)
    print(f"    {rec.get('clip_model')} on {encoder.device}, {searcher.n_cards:,} cards in index")

    rows = []
    t0 = time.time()
    for i in range(0, len(sample), args.batch):
        chunk = sample[i:i + args.batch]
        originals = [read_image(PROJECT_ROOT / manifest[cid]["image_path"]) for cid, _, _ in chunk]
        for d in DISTORTIONS:
            imgs, keep = [], []
            for (cid, lang, t), img in zip(chunk, originals):
                if img is None:
                    continue
                rng = random.Random(f"{args.seed}:{cid}:{d.label}")
                imgs.append(d.apply(img, rng))
                keep.append((cid, lang, t))
            if not imgs:
                continue
            emb = encoder.encode_batch(imgs).astype(np.float32)
            scores, idx = searcher.index.search(emb, 5)
            for (cid, lang, t), sc, ix in zip(keep, scores, idx):
                retrieved = [searcher.card_ids[j] for j in ix if 0 <= j < searcher.n_cards]
                top1 = retrieved[0] if retrieved else ""
                true_name = (manifest[cid].get("name") or "").strip().lower()
                top1_name = (manifest.get(top1, {}).get("name") or "").strip().lower()
                rows.append({
                    "card_id": cid, "name": manifest[cid].get("name") or "",
                    "language": lang, "card_type": t,
                    "distortion": d.label, "kind": d.name, "strength": d.strength,
                    "rank": rank_of(cid, retrieved),
                    "top1_id": top1, "top1_name": manifest.get(top1, {}).get("name") or "",
                    "top1_score": round(float(sc[0]), 4),
                    "name_match": int(bool(true_name) and true_name == top1_name),
                })
        done = min(i + args.batch, len(sample))
        print(f"    {done}/{len(sample)} cards  ({time.time() - t0:.0f}s)")

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "robustness.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    first = next(img for img in map(lambda c: read_image(PROJECT_ROOT / manifest[c[0]]["image_path"]), sample)
                 if img is not None)
    save_examples(first, args.out / "robustness_examples.jpg", args.seed)

    summary = summarize(rows)
    cols = ["all", "en", "jp", "pokemon", "trainer"]
    heads = ["All", "EN", "JP", "Pokémon", "Trainer"]
    counts = {c: summary["none"][c]["n"] for c in cols if c in summary["none"]}
    md = [
        "# Recognition robustness: CLIP ViT-H-14 + FAISS",
        "",
        f"Generated by `py scripts/eval/robustness.py --per-stratum {args.per_stratum} --seed {args.seed}`. "
        f"{counts.get('all', 0)} catalog images "
        f"(EN {counts.get('en', 0)}, JP {counts.get('jp', 0)}; "
        f"Pokémon {counts.get('pokemon', 0)}, Trainer {counts.get('trainer', 0)}), "
        f"{len(DISTORTIONS)} conditions, index of {searcher.n_cards:,} cards. "
        "Per-image rows: `results/robustness.csv`.",
        "",
        "![Distortions](robustness_examples.jpg)",
        "",
        "The undistorted image is in the index, so *none* is ~100% by construction. "
        "The drop under each distortion is what matters. A miss on *none* means another catalog "
        "entry has a near-identical image (reprint or duplicate listing).",
        "",
        "## Top-1 accuracy (exact card_id)",
        "",
        markdown_table(summary, "top1", cols, heads),
        "",
        "## Top-5 accuracy (exact card_id)",
        "",
        markdown_table(summary, "top5", cols, heads),
        "",
        "## Top-1 name accuracy (same card name, any printing)",
        "",
        markdown_table(summary, "name1", cols, heads),
        "",
    ]
    md_path = args.out / "robustness.md"
    old = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    if "## Findings" in old:  # hand-written analysis survives re-runs
        md.append(old[old.index("## Findings"):].rstrip() + "\n")
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(f"\n{markdown_table(summary, 'top1', cols, heads)}\n")
    print(f"  ✓ {csv_path.relative_to(PROJECT_ROOT)} ({len(rows):,} rows)")
    print(f"  ✓ {md_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
