# Architecture

## Overview

PokéScanner captures a screen region with DXcam, finds the auction card with a YOLO-OBB detector, identifies it with CLIP ViT-H-14 + FAISS, verifies with OCR, looks up raw prices (SQLite, TCGPlayer) and graded prices (PriceCharting), then pushes results over a WebSocket to a browser overlay.

| Layer | Tech | Code |
|---|---|---|
| Screen capture | DXcam (DXGI), mss fallback | `app/scanner.py`, `app/roi.py` |
| Card detection | YOLO OBB (ultralytics), conf 0.30 / iou 0.4, then size + position filters in `detect()` | `detection/card_detector.py` |
| Card recognition | OpenCLIP ViT-H-14 (laion2b_s32b_b79k) + FAISS | `recognition/clip_encoder.py`, `recognition/faiss_search.py` |
| Slab label detection | YOLO OBB (custom trained) | `app/scanner.py` (`_do_slab_pass`) |
| Slab company / label type | CLIP + slab FAISS | `recognition/slab_faiss_search.py` |
| Grade OCR | EasyOCR fast mode | `recognition/slab_ocr.py` |
| Stream OCR (seller / shipping) | EasyOCR | `app/scanner.py` |
| Raw prices | SQLite (TCGCSV → TCGPlayer) | `pricing/price_db.py` |
| Graded prices + pop | PriceCharting scrape + 24 h cache | `pricing/slab_prices.py` |
| Overlay | FastAPI + uvicorn + WebSocket, vanilla JS | `overlay/server.py`, `overlay/static/overlay.html` |
| Native overlay (optional) | PyQt6 WebEngine, separate process | `overlay/qt_overlay.py` |
| Hotkeys | pynput | `app/scanner.py` |

## Package layout

```
pokescanner/
├── cli.py            argparse → mode functions
├── paths.py          PROJECT_ROOT and friends (everything resolves from here)
└── app/
    ├── startup.py    load_settings, check_data_ready, inject_card_backs, check_and_refresh_prices, _warmup_yolo
    ├── scanner.py    run_scanner(): live loop (one large closure, see "Code style")
    ├── demo.py       run_demo(): --demo
    ├── slab_tests.py run_slab_test(), run_slab_price_test()
    └── roi.py        select_roi_interactive()
```

**Path contract:** `card_manifest.json` stores image paths relative to the repository root (`data/card_images/...`), and every module resolves them as `PROJECT_ROOT / path`. Keep `data/`, `models/`, `configs/` at the top level.

## Scanner loop (`app/scanner.py: run_scanner`)

```
DXcam frame (30 fps)
  → browser focus / occlusion check (pauses when the stream is covered)
  → auto-OCR timer (seller/shipping, every 30 s, background)
  → freeze check (5 s after a match; early break when the top-1 card changes)
  │   └── slab accumulator passes keep running during the freeze
  → YOLO card detect (conf 0.30 + size/position filters)
  → CLIP encode the crop; the full frame only if the crop scores < 0.70 (settings.json → latency)
  → FAISS top-5
  → OCR card-number verification (bottom-left of the crop), only on close calls; off by default
    because it read no number on any validation stream frame (settings.json → latency)
  → dedup (_last_scan_ids)
  → push overlay (OverlayUpdate via WebSocket)
  └── slab accumulator: 3-pass YOLO+FAISS vote → grade OCR → PriceCharting prices
```

Startup also re-runs `scripts/data/fetch_tcgcsv_prices.py` in a background thread when `data/prices/last_refresh.txt` is older than 24 h.

## Slab pipeline

Detects graded slabs (PSA/BGS/CGC/SGC/TAG/ACE) shown above the card.

**Gates** (all must pass before FAISS runs):
1. Slab YOLO conf ≥ 0.52
2. Aspect: `slab_w ≥ slab_h × 1.5` (landscape strip)
3. Height: `slab_h ≤ card_h × 0.35` (thin label)
4. Position: `_slab_position_ok()`, above the card, centred, width 45–140% of the card
5. YOLO streak ≥ 2 consecutive frames
6. Card back not showing (`_showing_card_back`)

**Accumulator** (`_slab_accum = {scan_id, n_slots, card_ids, passes, retries}`):
- Each pass appends `{top3, best_score, crop}`.
- A score jump > 0.12 resets passes **only if** the top-1 company+label_type changed.
- After 3 passes: weighted vote over all top-3 results, multiplied by `_color_vote_factor` (HSV checks for CGC Pristine gold, CGC modern red, BGS Black Label).
- `winner_confidence` = mean winner score across passes. `< 0.585` → UNKNOWN + retry (max `SLAB_MAX_RETRIES = 2`); `≥ 0.585` → company OCR.

**OCR sequencing** (`_slab_ocr_seq`): 0 = nothing fired, 1 = generic OCR (early, pass 1, `co=None`), 2 = company OCR (after a confident vote). Higher seq wins; `_bg_slab_ocr` drops results with `seq < _slab_ocr_seq[0]`. `_push_unknown_state()` only fires while seq < 1, so it never overwrites early-OCR prices.

**Background OCR** (`_bg_slab_ocr`): OCR grade → push grade (prices loading) → fetch PriceCharting (fast if warm-cached) → push full `slab_info` → population (slot 0) → graded variant prices (slot 0, `slab_lookup.get_variants()`).

## Overlay protocol

- **Full update** (`push_update`): `OverlayUpdate` JSON → `renderFull(data)`
- **Patch** (`push_patch`) → `applyPatch(data)`:
  - `{type:"patch", slot:N, field:"slab_info", value:{...}}`
  - `{type:"patch", slot:N, field:"market_price", value:"$X.XX"}`
  - `{type:"stream_info", shipping_cost:X, seller_name:"..."}`

`slab_info`:
```json
{
  "company": "PSA",            // "?" = unknown
  "grade": "10",               // null = loading, "?" = unknown
  "grade_name": "Gem Mint",
  "label_type": "standard",
  "price": "$89.50",           // or "N/A" / "Err"
  "price_val": 89.50,
  "is_estimate": false,
  "all_prices": { "Grade 10": {"display": "$45", "price": 45.0} },
  "graded_variants": [ {"name": "Reverse Holo", "price": "$30", "price_val": 30.0} ],
  "pop_count": 1234,
  "url": "https://www.pricecharting.com/game/..."
}
```

**Rendering** (`overlay.html`): `slabHtml(slab, compact)` (compact for slots 1/2); GRADED section shows the generic label ("Grade 10", a synthetic median) and the brand label ("PSA 10") with max bid; `slabMaxBid(price) = (price − shipping) × 0.82`; `currentShippingCost` is synced from every update / `stream_info` patch; click slot 0 to pin (up to 3 pins).

**HTTP routes** (`server.py`): `GET /` (overlay page), `WS /ws`, `GET /card-image/{set_id}/{card_id}`, `GET /card-by-id/{card_id}`, `GET /slab-logo/{company}`, `GET /pin-data/{tcg_pid}` (graded prices for pinned cards), `POST /overlay-visible` (used by the Qt overlay to pause scanning while hidden).

## Pricing constants

```python
SHIPPING_COST   = 1.00   # default; updated by F4 / auto-OCR
MAX_BID_MARGIN  = 0.82   # 82% of (market − shipping)
SLAB_BID_MARGIN = 0.82   # mirrors JS SLAB_BID_MARGIN
```

## Data files

| Path | Produced by | In git? |
|---|---|---|
| `data/card_manifest.json` | `download_all_en.py`, `download_tcgcsv_jp.py`, `download_pricecharting_extras.py` | bundle |
| `data/card_images/` | same | bundle |
| `data/embeddings/` | `build_embeddings.py` | bundle |
| `data/prices/pokescanner.db` | `build_db.py` + price fetchers | bundle |
| `data/prices/tcgcsv_mapping.json` | downloaders / `fetch_tcgcsv_prices.py --build-mapping` | bundle |
| `data/prices/pricecharting_mapping.json`, `unmapped_pricecharting.json` | `build_pricecharting_map.py` + `fix_mapping.py` | bundle |
| `data/prices/slab_price_cache.json` | scanner (24 h cache) | bundle |
| `data/prices/pc_blocklist.json` | hand-edited | ✅ |
| `data/slab_labels/`, `slab_manifest.json`, `slab_embeddings/` | hand-sorted crops + `build_slab_embeddings.py` | ✅ |
| `data/slab_logos/`, `data/card_backs/` | static assets | ✅ |
| `data/train_frames/`, `train_labels/`, `slab_training/` | collectors + annotators | training bundle |
| `data/yolo_real_dataset/`, `slab_real_dataset/` | `retrain_*.py --build-only` | rebuilt locally |
| `models/*.pt` | `retrain_*.py` | ✅ |
| `models/*.engine` | `export_trt.py` | local only (GPU-specific) |
