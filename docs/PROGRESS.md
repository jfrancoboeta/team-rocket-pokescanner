# Progress Log & Project History

Running log of what changed, what was tried, and what was dropped. **Add an entry per working session** (newest last) so collaborators and AI assistants can see why things are the way they are. Keep the *Approaches tried and abandoned* section up to date when a plan changes: it is the main reason this file exists.

---

## Approaches tried and abandoned

### 1. Synthetic YOLO training data → replaced by real stream frames
**Tried:** `train_yolo_synthetic.py` generated 8,000 train + 2,000 val images by compositing downloaded card scans onto procedurally drawn backgrounds (wood grain, playmats, felt, concrete, marble, dark "stream" backdrops) with rotation, perspective and lighting augmentation, then trained YOLOv8n-OBB (50 epochs, 640 px).

| | |
|---|---|
| ![synthetic example 1](history/synthetic_examples/synthetic_01.jpg) | ![synthetic example 2](history/synthetic_examples/synthetic_02.jpg) |

**Result:** failed completely on real streams. The model learned "clean scan on a flat texture" and did not transfer to real Whatnot frames: hands, sleeves, toploaders, glare, motion blur, compression, and many cards on screen at once with only one being the auction card.

**Now:** `scripts/training/collect_frames.py` → `annotate_frames.py` → `retrain_yolo.py`, trained only on hand-annotated real stream frames (including negative frames with no card). Same approach for the slab label detector. Real-data training curves:

| Card detector | Slab label detector |
|---|---|
| ![card](history/card_detector_training_results.png) | ![slab](history/slab_detector_training_results.png) |

Removed in the repository restructure: the script and its 766 MB `data/yolo_dataset/`.

### 2. TCGdex as the primary card + price source → TCGCSV (TCGPlayer mirror)
The original plan (old `CHECKLIST.md`) downloaded ~18k cards from TCGdex. Replaced by `download_all_en.py` / `download_tcgcsv_jp.py` on TCGCSV, which gives 600×825 images, USD TCGPlayer prices and product URLs. TCGdex survives only in `refresh_prices.py` as a supplementary price source for cards TCGCSV doesn't cover. Only categories 3 (EN) and 85 (JP) exist on TCGCSV; Topps is absent.

### 3. Perceptual-hash pre-filter → plain CLIP + FAISS over every card
Stage 1 of the original pipeline: dHash/pHash/wHash + colour histograms (`build_hashes.py`, `recognition/hash_filter.py`) to narrow 18k cards to ~100 before CLIP. FAISS search over all ~57k embeddings is already sub-millisecond, and the scanner never wired the hash stage in. Removed in the restructure along with `data/hashes/`.

### 4. GOT-OCR 2.0 for slab grades → EasyOCR fast path
GOT-OCR 2.0 is an autoregressive vision-LLM and took ~3 s per label, too slow for a 3-second auction. Replaced by EasyOCR on a small CLAHE-enhanced crop with a 2× upscale retry (`recognition/slab_ocr.py`, formerly `got_ocr.py`). PaddleOCR was also in the old requirements but never used at runtime.

### 5. Modules built but never integrated
Removed in the restructure; recover them from the original folder if revisited:
- `recognition/ocr_fallback.py`: OCR + fuzzy name match when CLIP confidence < 0.80.
- `recognition/variant_detector.py`: 1st Edition stamp, shadowless, holo vs reverse holo, stamped promos.
- `slab_detection/slab_detector.py`: superseded by YOLO + slab FAISS directly in the scanner.
- `capture/` (`screen_capture`, `change_detector`, `roi_selector`): the scanner has its own DXcam loop and ROI selector.
- `utils/logger.py`, `utils/preprocessing.py`.

### 6. Unanimous slab vote bypassing the confidence threshold → reverted
When all 3 accumulator passes agreed, the 0.585 confidence threshold was skipped. This accepted confident-but-wrong labels, so it was reverted in the 2026-04-20 session. Agreement no longer bypasses the threshold.

### 7. `faiss-gpu` → `faiss-cpu`
There are no `faiss-gpu` pip wheels for Windows. The scanner already calls `FAISSSearch(use_gpu=False)`, and CPU search is fast enough.

### 8. Making YOLO detect the close-up demo photos → OpenCV fallback in the demo only
`card_detector.pt` finds no card in `samples/*.jpeg` (max confidence 0.015, threshold 0.30), so `--demo` used the full image and returned the wrong Vivillon printing. The card fills about half of these 3024×4032 phone photos, but at most 34% of the frame (median 12%) in the 143 labelled training frames in the data bundle. Tried on the three samples on 2026-12-17:
- **Downscaling to stream size (1920 px)** before YOLO: no change (max confidence ≤ 0.03). YOLO letterboxes every input to imgsz 1024 anyway, so only the interpolation changes, not how much of the frame the card fills.
- **Zooming out** (photo centred on a canvas 1.5–3× larger, so the card covers a stream-like share): YOLO fires, but only in a narrow band. ×2 after a 1280 px downscale finds all three cards, ×1.75 or ×2.25 already loses one, and after a 1920 px downscale no zoom finds all three. Too fragile to rely on.
- **OpenCV fallback at full resolution**: crops the artwork box of `IMG_2960` and returns the wrong card (Hilda, JP, 0.724, which beats the full-image score).

**Kept:** `app/demo.py` downscales inputs larger than 1920 px, and falls back to the OpenCV detector when YOLO finds nothing. The live scanner still uses YOLO alone: it was trained with negative frames so it stays quiet when no card is shown.

### 9. Retraining the card detector with early stopping on the frozen val split
The first retrain on the new frames (2026-12-18, `patience=25`) stopped after 26 epochs. The frozen 54-frame val split is already near its ceiling for v1 (mAP50-95 0.989), so val mAP stopped improving at epoch 1 and the "best" checkpoint was barely trained. **Kept:** a fixed 100 epochs with early stopping off (`patience=0`), and model choice from the unseen-stream test set instead of val mAP.

---

## Known issues / TODO

- **F4 before the first frame**: `_ocr_stream_info(frame)` in `app/scanner.py` uses the `frame` from the previous loop iteration. Pressing F4 before any frame has been grabbed would raise `NameError`. Harmless in practice; marked `# noqa: F821`. Proper fix: pass `camera.get_latest_frame()`.
- **`card_variants` legacy field** is still written in the no-grade paths of `_bg_slab_ocr`; should become `graded_variants`.
- **Graded variants** are fetched for slot 0 only, and need a `get_variants()` mapping in `pricecharting_mapping.json`.
- **`estimate_price_for_grade`** may return `None` for obscure grades, with no fallback display.
- **`AUTO_OCR_INTERVAL`** (30 s) is hard-coded; could move to `configs/settings.json`.
- **Seller auto-OCR** is best-effort on a small top-left crop; F4 is the fallback.
- **YOLO card detector** was trained mostly on English cards and may miss Japanese cards and promos. It also misses close-ups where the card fills more of the frame than in any training frame (> ~35%), such as `samples/*.jpeg`; the demo falls back to OpenCV for those (*Abandoned #8*).
- **TRT engines** must be re-exported after every YOLO retrain, and per GPU.
- **Card detector input size depends on TensorRT**: `export_trt.py` builds the card engine at 640 px, while `card_detector.pt` runs at its training size, 1024. Detections differ between machines with and without an engine: YOLO finds the card in `IMG_2959.jpeg` at 640 but not at 1024.
- **OpenCV fallback drops a centred card at some image sizes**: `_detect_opencv` de-duplicates detections (80 px) before `detect()` removes contours larger than 75% of the frame. When the adaptive-threshold strategy returns a contour covering ~95% of the frame, that contour takes the frame centre and the real card is discarded as its duplicate. Seen on `IMG_2959.jpeg` at 1600 and 2240 px (found at 1280, 1920 and 2560). Skipping contours above 75% of the frame before de-duplicating finds it at every size tested. Not changed before the Phase 3 freeze, because the live scanner uses this code when YOLO can't load.

---

## Session log

### 2026-04-19
1. **Slab confidence threshold** lowered from `< 0.60` to `< 0.585`; it was rejecting valid detections (e.g. 0.596).
2. **Auto-OCR of seller/shipping** (Group B): seller from the top-left 10%×15% crop, shipping from the bottom-left crop (regex on "ship", "free", `$X.XX + taxes`). Pushes a `stream_info` patch on change.
3. **Graded variants (PriceCharting)** replaced TCGPlayer raw variants in the slab table (`slab_lookup.get_variants()`), slot 0 only. Field renamed `card_variants` → `graded_variants`.
4. **Unknown-slab fix**: `_push_unknown_state()` no longer overwrites grade + prices already pushed by early OCR (`seq >= 1`).
5. **`stream_info` patch** in `overlay.html` updates shipping/seller in place.
6. Created `CLAUDE.md`.

### 2026-04-19 (continued)
1. Unanimous top-1 auto-accept (later reverted, see *Abandoned #6*).
2. **Synthetic "Grade 10" price**: median of non-premium brand-10 prices, since PriceCharting has no generic row.
3. **N/A / Err price states**: no PC mapping → `N/A`; HTTP error → `{"_error": "HTTP 403"}` (not cached) → red `Err`.
4. **Colour vote factor** (`_color_vote_factor`, HSV pixel math < 0.5 ms): boosts/penalises CGC Pristine (gold), CGC modern (red), BGS Black Label (dark).
5. **Slab stall fix**: a score jump > 0.12 only resets passes if the top-1 identity changed.
6. `download_all_en.py`: `--list-categories`, `--extra-categories`; manifest/mapping preservation fixes (was silently deleting `ja-` cards).
7. `download_tcgcsv_jp.py`: removed a fallback that could return category 3 (English).
8. New `audit_dataset.py`. Deleted the obsolete `download_cards.py`, `download_jp_cards.py`.

### 2026-04-20
1. **Product filtering** in both download scripts (`is_product`): a card number means never a product; no number + product keyword means skip.
2. **`clean_tcg_products.py`**: retroactive cleanup; flagged 2,959 product entries.
3. **`pc_blocklist.json`** + blocklist support in `download_pricecharting_extras.py` (Method B). Method C tries TCGPlayer first, then a PriceCharting fallback.
4. `build_db.py` NOT NULL crash fix (`info.get("name") or "Unknown"`).
5. Reverted the unanimous-vote threshold bypass.
6. **PC card prices**: `_pc_id_map` (card_id → pc_id) + background `_fetch_pc_price_patch()`; new `SlabPriceLookup.fetch_pc_ungraded_price()`.

### 2026-11-20: Repository restructure
Turned the working folder into a collaborative GitHub repository (`repository/`). **No runtime logic changed**; verified by running `--demo` on the same images in both trees (identical detections, matches and scores) and by starting the live scanner from the new tree.

- `src/` → `pokescanner/` package. `main.py` (2,366 lines) split by mode into `pokescanner/app/{startup,scanner,demo,slab_tests,roi}.py` + `pokescanner/cli.py`; `run_scanner` moved verbatim. `main.py` is now a 6-line shim.
- `pokescanner/paths.py` is the single source of `PROJECT_ROOT` / `DATA_DIR` / ….
- `overlay.html` → `pokescanner/overlay/static/`; `got_ocr.py` → `slab_ocr.py`.
- `scripts/` grouped into `setup/`, `data/`, `cleaning/`, `index/`, `training/`; fixed every "Next: py scripts/…" hint, including references to scripts that no longer existed.
- New: `setup.ps1`, `scripts/setup/{check_setup,install_data,make_data_bundle}.py`, `tests/`, GitHub Actions CI (ruff + pytest), `pyproject.toml`.
- `requirements.txt` rewritten from actual imports: added `easyocr`, `httpx`, `beautifulsoup4`, `mss`, `curl_cffi`, PyQt6; removed unused `paddleocr`, `fuzzywuzzy`, `ImageHash`; `faiss-gpu` → `faiss-cpu`; CUDA torch via `--extra-index-url`.
- Debug output moved from `demos/*debug*` to `output/`; sample images to `samples/`.
- Large data distributed as `pokescanner-data-core.zip` (6.8 GB) / `-training.zip` (0.6 GB) instead of git. `setup.ps1` → `install_data.py` downloads them from the URLs in `configs/data_sources.json` after a y/N prompt (resume, SHA-256 verify, extract, version marker for updates). Hosting: **private Hugging Face dataset under an organization** (private personal repos can't be shared; the card scans are copyrighted, so not public). The installer sends the saved HF token, and on 401/403 asks for a Read token once and saves it. Google Drive is supported via gdown but rate-limits large public files.
- Moved the pre-restructure working folder to `../localdev/` (reference copy only, not maintained).
- Fixed a plug-and-play bug found while testing: with an unpinned `torch`, pip resolved to the newest **CPU** wheel on PyPI instead of the CUDA build. Now pinned to `torch==2.11.0+cu128` / `torchvision==0.26.0+cu128`, and other key libraries are capped at their tested major versions.
- Removed dead code: `preprocess_slab_crop_old`, `_ocr_slab_easyocr`, the unused modules in *Abandoned #3–#5*, the synthetic trainer, `cleanup.py`, root `yolo26n.pt` / `yolov8n-obb.pt`, `.onnx` exports, the outdated `CHECKLIST.md`.

### Pending from earlier sessions
- ✅ Product cleanup from 2026-04-20: verified on 2026-11-20, `clean_tcg_products.py` flags 0 products (already applied).
- Dataset audit on 2026-11-20: 61,128 manifest entries, 57,022 with images (93.3%). Missing: 2,901 `jp-tcg`, 1,204 `en-tcg`, 1 promo. Investigate with `audit_dataset.py --missing-by-set`, and try `download_pricecharting_extras.py --method-c`.

### 2026-11-20 (continued): Published + first full data update
- Published to GitHub (private): `jfrancoboeta/team-rocket-pokescanner`; CI green. Data bundles hosted in the private Hugging Face dataset `team-rocket-pokescanner/pokescanner-data`.
- Added `scripts/update_all.py`: one command for new sets → product cleanup → DB → prices → re-index (only when the manifest changed) → audit. `--prices-only`, `--pricecharting`, `--bundle`, `--dry-run`.
- **Fixed downloader crash** on TCGCSV entries with `"cleanName": null` (product 489339, SWSH10 Astral Radiance blister). `dict.get(k, default)` returns `None` for a present-but-null key; now `get(...) or ...`, and nameless entries are skipped. Same fix in the JP downloader. (Same class of bug as the 2026-04-20 `build_db.py` NOT NULL fix: watch for it in any TCGCSV field.)
- First full `update_all.py` run: manifest 61,128 → **63,217** entries, embeddings 57,022 → **59,328** images. Core bundle rebuilt (62,273 files, 7.40 GB) and re-uploaded. **Upload stalls** (connection stuck in `CloseWait`, 0 CPU) happened with both `hf upload` and `hf upload-large-folder` on `hf_xet` 1.4.3; upgrading to `hf_xet` 1.8.0 fixed it, and the re-upload took 50 s thanks to chunk-level dedup (only changed chunks are sent). Also note: the repo lives in OneDrive, which syncs the multi-GB zips in `dist/` and competes for upload bandwidth.

### 2026-12-17: Phase 3 robustness test, data tests, README (Faisal)
- **Recognition robustness test** (#5, `faisal/robustness`): `py scripts/eval/robustness.py` runs 500 catalog images (125 per EN/JP × Pokémon/Trainer, seed 0) under 15 distortions. Card type isn't in the manifest, so it comes from TCGCSV `extendedData` (`Card Type` in EN, `CardType` in JP), fetched per set and cached in `output/tcgcsv_card_types.json`. Results in `results/robustness.md`: baseline 98.2% top-1; worst are 50 px low-res (46%), σ=6 blur (63%), −25° rotation (57%); JPEG/glare/brightness stay at 79–93% top-1 and 96–99% top-5. Trainer < Pokémon and JP < EN under every distortion. Wrong top-1 matches score as high as correct ones, so the confidence threshold can't catch them. All 9 baseline misses are byte-identical reprint images. Full run: ~3 min on an RTX 5070 Laptop.
- **Data pipeline unit tests** (#8, `faisal/data-tests`): `tests/test_data_pipeline.py`. To make them testable without changing behaviour: `product_name()` / `product_card_number()` helpers in both downloaders, and `count_images()` in `audit_dataset.py`.
- **README** (#6, #7, `faisal/readme-docs`): `## Dataset` and `## Modules and scripts` sections. Numbers from the bundle v2 audit (63,217 entries, 59,328 images), not the older 61,128 / 57,022.
- Found while testing, not fixed: `build_db.py` reads `image_local_path` from the manifest, but the downloaders write `image_path`, so `cards.image_path` in the DB is empty. Harmless today because the overlay falls back to the manifest.

### 2026-12-17: Demo detector check (Faisal)
- **`--demo` check fixed** (`faisal/demo-detector`): on `samples/IMG_2959.jpeg` the demo printed `Detected 0 card(s) — using FULL` and the SM - Forbidden Light Vivillon (0.711), with the ME03 printing second (0.710). Cause and what was tried: *Abandoned #8*. `app/demo.py` now downscales inputs larger than 1920 px, falls back to the OpenCV detector when YOLO finds nothing, and says `by OpenCV fallback` when it does. `scanner.py` and `card_detector.py` are unchanged.
- Demo results without a TensorRT engine (the same in either input order):

  | Sample | Before (FULL) | After (CROP, OpenCV fallback) |
  |---|---|---|
  | `IMG_2959` | Vivillon (SM - Forbidden Light) 0.711 | **Vivillon (ME03: Perfect Order) 0.901** |
  | `IMG_2958` | Aegislash (ME03) 0.808 | Aegislash (ME03) 0.835 |
  | `IMG_2960` | Rosa's Encouragement, 30th Celebration Reverse Holo (Deck Exclusives) 0.715 | Rosa's Encouragement, Cosmos Holo (Prize Pack) 0.872. The ME03 printing is #4 (0.832): the variants share the artwork |

- The old ≈0.871 in `CLAUDE.md` was most likely measured with a TensorRT engine. Running the `.pt` at the engine's 640 px makes YOLO detect `IMG_2959` (confidence 0.308, just above 0.30) and gives 0.888 with the old demo, 0.870 with the new one (YOLO's crop, no fallback). `CLAUDE.md` and `CONTRIBUTING.md` now give both numbers.

### 2026-12-18: Unseen-stream test set and detector v2 (Juan)
- **Capture:** `auto_capture.py` on 4 streams for 15 min at 1 frame/s, deduplicated: 1,083 frames. Kryptology, sopheeon and legacy → training; edgerips held out as the test set.
- **Labelling:** `prelabel.py` drafts with v1, then every non-trivial frame checked by eye. Auto-accept at conf ≥ 0.85 for training only (422 frames). Card backs found with the scanner's own BACK-* FAISS entries: 19 confident v1 drafts were backs, so auto-accept alone would have labelled them positive. Card backs and booster packs are labelled negative; slabs are boxed on the card inside the slab. Juan redrew 22 frames (18 slabs on the stand, where v1 draws nothing) in `review_labels.py`, after fixing its click offset and window size on high-DPI screens.
- **Test set** (#1, #24): 321 edgerips frames, 275 with verified labels (259 positive, 16 negative), 46 hard frames apart, plus `presence.json` (present/absent marked by eye without model output). Bundle `pokescanner-data-test.zip`, `install_data.py --test`. **Bias:** the boxes are v1's own drafts, so box metrics on `labels/` favour v1 (mAP50-95 0.987); compare models with the frame-level rates on `presence.json`.
- **Detector v2** (`models/card_detector_v2.pt`): fine-tuned from v1 on 852 frames (159 old + 693 new), fixed 100 epochs, same hyperparameters as `retrain_yolo.py`, val = the frozen 54-frame split. The scanner still loads `card_detector.pt` (v1).

  | Test set (edgerips), conf 0.30 | v1 | v2 |
  |---|---|---|
  | Card found, 298 present frames | 99.0% | 94.6% |
  | Clear frames (259) | 100% | 100% |
  | Hard frames (39: blur, two cards, half hidden) | 92.3% | 59.0% |
  | False trigger, 16 frames with no auction card | 10 | 1 |
  | Frozen val mAP50-95 (54 frames, hand-drawn labels) | 0.989 | 0.990 |

  v2 trades detections on blurry or in-motion frames for far fewer false triggers (card wall, packs, backs). Raw `YOLO.predict`, not `CardDetector.detect()` (no size/position filters); #9 measures the scanner path.
- Still open on #1: `truth.csv` (card identity per frame) and slab test frames.
- **Live latency** (#26): 22 minutes on a Whatnot stream with `--overlay-chrome --log-latency` (TensorRT card engine). Capture → overlay painted: median 152.4 ms, p95 210.3 ms over 64 overlay updates, so the 100 ms budget is met offline (57.8 ms recognition steps) but not live. Detect 47.9 ms and crop encode 44.6 ms, about 2× the offline replay, because the GPU also decodes and renders the stream in Chrome. Raw log in `results/latency_live_20261218.csv`.
- Closed #1 (without `truth.csv` and slab test frames), #2 and #3 (target not met live, documented).

### 2026-12-18: Final docs pass (Faisal)
- **Dataset public:** the Hugging Face dataset is now public, so the instructor can download the bundles without an account (README in #31; `docs/COMMANDS.md` §8 in #30). The installer's token prompt only appears if a download is refused.
- **README (#30):** Objectives rows for detection and slabs give the #9 / #10 results; dataset contents, folder layout and how the test set was built; every module, script and test added in Phase 3 listed; full reproduction commands for #9 and #10; known issues for detector v1's false triggers on new streams and for recognition on new streams not being measured.
