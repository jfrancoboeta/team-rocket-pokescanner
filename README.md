# Team Rocket: PokeScanner

**Real-time Pokémon TCG card recognition and pricing for Whatnot livestreams.**

PokéScanner watches a region of your screen where a Whatnot stream is playing, identifies the card (or graded slab) the seller is holding, and shows name, market price, graded prices and a **max-bid** in a browser overlay. It is built for 3-second sudden-death auctions, so everything runs locally on your GPU in well under a second.

```
Screen (DXcam) → YOLO card detect → CLIP ViT-H-14 → FAISS top-5 → (card-number OCR, off by default)
              → SQLite (TCGPlayer) + PriceCharting (graded) → WebSocket → overlay
```

> Results and analysis: [docs/RESULTS.md](docs/RESULTS.md) · Deep dive: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Every command: [docs/COMMANDS.md](docs/COMMANDS.md) · History & lessons: [docs/PROGRESS.md](docs/PROGRESS.md)

---

## Problem statement

On Whatnot, sellers auction Pokémon cards live on a phone-camera stream. Many auctions are **sudden death**: once the timer starts, a buyer has about **3 seconds** to bid. To bid well they must know the exact printing, because lookalike cards differ hugely in price (in our tests a $0.18 2026 Vivillon and a $55.29 Southern Islands Butterfree were the #1 and #3 matches for the same photo). Existing tools don't fit: phone scanner apps (TCGplayer, Collectr) need the card in your own hands, and price guides need a manual search. Nothing identifies a card from someone else's compressed, cluttered live video within seconds.

PokéScanner watches the stream on the buyer's own screen, finds the card being auctioned, identifies the exact printing among ~59,000 reference images, and shows its price and a recommended maximum bid before the timer runs out.

## Objectives

| Objective | Target | Measured (status) |
|---|---|---|
| Find the auction card in a stream frame and ignore display racks | High recall, few false alarms on frames with no auction card | Detector v1 (the one the scanner loads), through the scanner's own `detect()`: no misses on the 41 frozen val frames with a card, false alarm on 1 of 13 without ([results/detection_val.md](results/detection_val.md)). On an unseen stream it finds the card in 99.0% of 298 frames but **fires on 10 of 16 frames with no auction card** (card walls, packs, backs) ([results/detection_test.md](results/detection_test.md)) |
| Identify the exact printing | Correct top-1 card | Top-1 98.2% on undistorted catalog images, 46–93% under stream-like distortions ([results/robustness.md](results/robustness.md)) |
| Fast enough for a 3-second auction | ≤ 100 ms from capture to overlay | Recognition steps: median 57.8 ms, p95 70.2 ms (was 167.5 / 295.8 ms) on the validation frames, offline. **Live end-to-end (capture → overlay painted): median 152 ms, p95 210 ms, so not met**: detect and CLIP encode run about 2× slower live, sharing the GPU with the stream ([results/latency.md](results/latency.md)) |
| Price and max bid | Market price + `(price − shipping) × 0.82`, "no bid" below shipping | Implemented ([pokescanner/pricing/bidding.py](pokescanner/pricing/bidding.py), unit-tested) |
| Graded slabs | Grading company, label type and grade, graded price | Slab label detector mAP50 0.989. On 39 unseen val frames read by eye: label found 39/39, company right on 32 of 33 supported slabs, grade right on 32 of 38 (84.2%) ([results/slab_accuracy.md](results/slab_accuracy.md)) |
| Work on new streams, not just the ones we trained on | Metrics on frames from streams never used in training | **Detection met with a tradeoff.** On 321 frames from an unseen stream (edgerips), v1 found a card in 99.0% of frames but fired on 10 of 16 frames with no auction card; v2 found 94.6% and fired on 1. Both found 100% of clear cards ([`docs/RESULTS.md`](docs/RESULTS.md)). Recognition on new streams is not measured (no card identities for the test frames). |

---

## Requirements

| | |
|---|---|
| **OS** | Windows 10/11 (screen capture uses DXGI) |
| **GPU** | NVIDIA, 8 GB+ VRAM recommended (developed on an RTX 5090 Laptop) |
| **Driver** | Supports CUDA 12.8 (any recent Game Ready / Studio driver) |
| **Python** | 3.11 – 3.13 |
| **Disk** | ~25 GB free during setup, ~17 GB after (data, CLIP weights, packages) |

---

## Quick start

### 0. Access (once)

The card data is in a **public** Hugging Face dataset ([`team-rocket-pokescanner/pokescanner-data`](https://huggingface.co/datasets/team-rocket-pokescanner/pokescanner-data)). Setup downloads it directly; no account or token is needed.

### 1. One command

```powershell
git clone https://github.com/jfrancoboeta/team-rocket-pokescanner.git pokescanner
cd pokescanner
.\setup.ps1
```

`setup.ps1` does everything:

1. Creates a `.venv` and installs `requirements.txt`, including the **CUDA** build of PyTorch.
2. Downloads the card data bundle, **after asking**:
   ```
   Setup will download the core bundle (card images, embeddings, price DB, mappings): 6.82 GB
   (needs ~14.33 GB free during install, you have 512.40 GB)
   Download now? [y/N]
   ```
   Answer `n` and setup stops without changing anything. The download resumes if interrupted, is verified by SHA-256, is extracted into `data/`, and then the zip is deleted.
3. Runs the setup doctor. Every line should be ✓.

| Option | Effect |
|---|---|
| `.\setup.ps1 -Training` | Also download the optional 0.6 GB YOLO training data |
| `.\setup.ps1 -Yes` | Don't ask before downloading |
| `.\setup.ps1 -NoVenv` | Install into the current Python instead of `.venv` |

Re-running `setup.ps1` is safe: installed data is skipped, and when a newer data bundle is published it offers the update.

<details>
<summary>Why a data bundle? / manual install</summary>

The card database (57k card images, CLIP embeddings, price DB, PriceCharting mappings) is ~7 GB, too big for git, and takes **days** to rebuild from scratch because of scraping rate limits. Download locations live in [`configs/data_sources.json`](configs/data_sources.json).

Manual steps, equivalent to `setup.ps1`:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
py scripts/setup/install_data.py            # add --training for the YOLO data, --test for the test set
py scripts/setup/check_setup.py
```
If you got a bundle zip some other way, run `py scripts/setup/install_data.py path\to\pokescanner-data-core.zip`, or extract it at the repository root (the archive already contains `data/`).
</details>

### 2. Run

Open the Whatnot stream in Chrome, then:

```powershell
py main.py --overlay-chrome
```

On first launch:
1. **CLIP ViT-H-14 weights (~4 GB)** and **EasyOCR models** download automatically (one time only).
2. You're asked to **draw a rectangle** over the stream video. It's saved to `configs/roi.json` (re-draw with `--select-roi`).
3. When the scanner says *All systems ready*, **click on the stream in Chrome**. The transparent overlay attaches to that window and follows it (move, resize, fullscreen). It hides itself and pauses scanning when Chrome is minimized or the active tab isn't a Whatnot live stream.

Other browsers: `--overlay-edge`, `--overlay-brave`, `--overlay-firefox`, `--overlay-opera`. Without a flag (`py main.py`) there's no native overlay. Open **http://127.0.0.1:8765** in a browser instead, or add it as an OBS *Browser Source*.

Prices refresh automatically in the background whenever they are more than 24 h old.

To pull newly released sets and refresh everything: `py scripts/update_all.py` (see [docs/COMMANDS.md](docs/COMMANDS.md)).

---

## Is it plug-and-play?

Close to it, with three things to know:

| Step | Automatic? |
|---|---|
| Python packages, incl. CUDA PyTorch | ✅ `pip install -r requirements.txt` (the file points pip at the PyTorch CUDA index) |
| CLIP + EasyOCR model weights | ✅ downloaded on first run |
| YOLO detectors (`models/*.pt`) | ✅ committed to the repo |
| Raw card prices | ✅ refreshed on startup when older than 24 h |
| Card database / images / embeddings | ✅ downloaded by `setup.ps1` after you confirm |
| **Capture region** | ❌ draw it once on first run (it depends on your screen) |
| TensorRT engines (optional speed-up) | ❌ `pip install tensorrt` + `py scripts/training/export_trt.py`; the `.pt` models are used otherwise |

New card sets are **not** downloaded automatically; see [Updating cards](docs/COMMANDS.md#2-new-card-sets-released).

---

## Run modes

| Command | What it does |
|---|---|
| `py main.py` | Live scanner (main use) |
| `py main.py --select-roi` | Re-draw the capture region |
| `py main.py --monitor 1` | Capture from a secondary monitor |
| `py main.py --overlay` | Also open the native transparent always-on-top overlay (PyQt6) |
| `py main.py --overlay-chrome` | Native overlay that tracks a Chrome window (also `-edge`, `-firefox`, `-brave`, `-opera`) |
| `py main.py --demo` | Identify cards from image files, e.g. `samples/IMG_2959.jpeg` |
| `py main.py --slab-test` | Test slab label detection on image files |
| `py main.py --test-slab-prices <image>` | Full slab pipeline: card ID + grade OCR + graded prices + population |
| `py main.py --log-latency` | Live scanner that also logs per-stage and capture-to-overlay timings to `output/latency_*.csv` |

### Hotkeys (live mode)

| Key | Action |
|---|---|
| **F2** | Force rescan (bypasses the 5 s freeze, clears the overlay) |
| **F4** | OCR the current frame for seller name + shipping cost |

Seller and shipping are also auto-detected every 30 s. Max bid = `(market − shipping) × 0.82`.

---

## Project structure

```
├── main.py                  Entry point (thin shim → pokescanner/cli.py)
├── setup.ps1                One-shot Windows setup
├── pokescanner/             Runtime package
│   ├── cli.py               Argument parsing → run modes
│   ├── paths.py             PROJECT_ROOT, DATA_DIR, MODELS_DIR, …
│   ├── app/                 Run modes: scanner (live loop), demo, slab_tests, roi, startup
│   ├── detection/           YOLO OBB card detector
│   ├── recognition/         CLIP encoder, card + slab FAISS search, slab OCR (EasyOCR)
│   ├── pricing/             SQLite price DB, PriceCharting graded prices, max-bid formula
│   ├── evaluation/          Offline evaluation helpers (robustness, oriented-box metrics)
│   └── overlay/             FastAPI/WebSocket server, Qt overlay, static/overlay.html
├── scripts/
│   ├── setup/               check_setup, install_data, make_data_bundle
│   ├── data/                Card downloads, price fetchers, DB builder, PriceCharting mapping
│   ├── cleaning/            Dataset audit + cleanup / manual review tools
│   ├── index/               CLIP embeddings + FAISS index builders (cards, slabs)
│   ├── eval/                Evaluation scripts (robustness, detection, slabs, latency)
│   └── training/            Frame collection, (model-assisted) labelling, YOLO retraining, TensorRT export
├── configs/                 settings.json, roi.example.json, streamer_profiles/, splits/ (frozen val frames)
├── models/                  card_detector.pt (v1, used by the scanner), card_detector_v2.pt, slab_detector.pt (+ local .engine files)
├── data/                    Committed: slab labels/logos/embeddings, card backs. Rest: data bundle
├── samples/                 Example stream screenshots for --demo
├── results/                 Evaluation results (tables, per-image CSVs, figures)
├── output/                  Debug crops written by demo/test modes (git-ignored)
├── docs/                    Architecture, command reference, results and analysis, progress log
└── tests/                   GPU-free unit + smoke tests (run in CI)
```

---

## Dataset

### Where it is and how to get access

The data is too large for git (~7 GB, 60k+ files), so it is published as three zip bundles in a **public Hugging Face dataset**: [`team-rocket-pokescanner/pokescanner-data`](https://huggingface.co/datasets/team-rocket-pokescanner/pokescanner-data). Anyone, including the instructor, can download it without an account.

1. Run `.\setup.ps1` (or `py scripts/setup/install_data.py --training --test`). It downloads the bundles, checks size + SHA-256 against [`configs/data_sources.json`](configs/data_sources.json) and extracts them into `data/`. Already have the zips? `py scripts/setup/install_data.py path\to\pokescanner-data-core.zip path\to\pokescanner-data-training.zip`.
2. The zips can also be downloaded by hand from the dataset page.

| Bundle | Zip size | Required | Contents |
|---|---:|---|---|
| `pokescanner-data-core.zip` | 7.4 GB | yes | card catalog, card images, CLIP embeddings + FAISS index, SQLite price DB, TCGplayer + PriceCharting mappings |
| `pokescanner-data-training.zip` | 0.6 GB | no | hand-labelled stream frames for the two YOLO detectors |
| `pokescanner-data-test.zip` | 0.03 GB | no | new-stream test set (`data/test_unseen/`): 275 labelled frames from edgerips, 46 hard frames, `presence.json` marked by eye. Install with `--test` |

Small, hand-made data lives in git: slab label crops (`data/slab_labels/`), slab embeddings, grading-company logos, card backs, the frozen validation splits (`configs/splits/`).

### Contents

Numbers from `py scripts/cleaning/audit_dataset.py` on data bundle v2:

| | Count |
|---|---:|
| Catalog entries (`card_manifest.json`) | 63,217 |
| … English (TCGplayer, `en-tcg-*`) | 29,538 |
| … Japanese (TCGplayer Japan, `jp-tcg-*`) | 30,562 |
| … PriceCharting extras (`pc-*`: promos, Topps, Korean, …) | 3,116 |
| Entries with an image on disk = cards in the search index | 59,328 (93.8%) |
| CLIP embeddings (ViT-H-14, 1024-d) | 59,328 |
| Price records in `pokescanner.db` | 78,855 |
| Cards mapped to PriceCharting (graded prices) | 36,562 |
| Card-detector frames (training bundle) | 213: 143 with a card, 70 negatives |
| Slab-detector frames (training bundle) | 192: 117 with a slab label, 75 negatives |
| Slab label crops (in git) | 121 in 9 classes (PSA 38, CGC 56, BGS 21, SGC 3, TAG 3) |
| Card-detector v2 frames | 852: the 159 v1 training frames + 693 new frames from 3 more streams |
| Unseen-stream test frames (test bundle) | 321: 259 with one card, 16 with no auction card, 46 hard (blur, two cards, half hidden) |
| Slab ground truth (in git, `configs/splits/slab_truth.csv`) | 39 val slab frames, company / label type / grade read by eye |

The 3,889 entries without an image (images that could not be downloaded) stay in the manifest for price lookups but are not in the search index, so they cannot be recognised.

### Folder structure after install

```
data/
├── card_manifest.json        card_id → name, set_id, set_name, local_id (card number), series,
│                             rarity, category, image_path (repo-relative), image_base_url, language
├── card_images/              one folder per set (840), e.g. card_images/en-SV08_Surging_Sparks/<productId>.jpg
├── embeddings/
│   ├── clip_embeddings.npy   59,328 × 1024 float32, L2-normalised
│   ├── faiss_index.bin       IndexFlatIP (inner product = cosine similarity)
│   ├── card_id_index.json    row i of the index → card_id
│   └── model_info.json       CLIP model, pretrained tag, build date
├── prices/
│   ├── pokescanner.db        SQLite: cards, prices (per variant), tcgplayer_links
│   ├── tcgcsv_mapping.json   card_id → TCGplayer productId, groupId, URL
│   ├── pricecharting_mapping.json / unmapped_pricecharting.json   graded-price IDs
│   ├── slab_price_cache.json 24 h cache of graded prices
│   └── pc_blocklist.json     (git) bad PriceCharting matches
├── train_frames/, train_labels/     card detector: stream frames + YOLO-OBB labels   (training bundle)
├── slab_training/frames/, labels/   slab-label detector: frames + YOLO-OBB labels    (training bundle)
├── slab_labels/<COMPANY>/<label_type>/   (git) hand-sorted slab label crops
├── slab_manifest.json, slab_embeddings/  (git) slab classes + their CLIP index
├── slab_logos/, card_backs/              (git) overlay logos; card backs injected as "not a card"
├── test_unseen/                          unseen-stream test set (test bundle): frames/, labels/,
│                                         presence.json (present/absent by eye), hard_frames/, README.md
configs/splits/card_detector_val.txt, slab_detector_val.txt   (git) frozen validation frames
configs/splits/slab_truth.csv                                 (git) hand-read slab labels for evaluation
```

### Sources and preprocessing

Every step is a script, so the dataset can be rebuilt (it takes days because of rate limits, hence the bundle). Full commands: [docs/COMMANDS.md](docs/COMMANDS.md); file-by-file provenance: [docs/ARCHITECTURE.md § Data files](docs/ARCHITECTURE.md#data-files).

1. **Download the catalog** from [TCGCSV](https://tcgcsv.com), a free daily mirror of TCGplayer: category 3 (English) with `download_all_en.py` and category 85 (Pokémon Japan) with `download_tcgcsv_jp.py`. Images are requested at 600×825 px. Gaps (promos, Topps, Korean, Japanese exclusives) are filled from [PriceCharting](https://www.pricecharting.com) by `download_pricecharting_extras.py`.
2. **Filter out sealed products.** TCGplayer lists booster boxes, tins, blisters, etc. next to cards. `is_product()` keeps anything with a card number and drops entries whose name contains a product keyword (`box`, `tin`, `blister`, `collection`, …, but not "box topper"). `clean_tcg_products.py` removed 2,959 products from earlier downloads; `clean_pc_images.py` / `review_pc_images.py` remove non-card PriceCharting images (keyword filter + manual review).
3. **Prices**: `build_db.py` builds the SQLite DB from the manifest; `fetch_tcgcsv_prices.py` adds TCGplayer market prices per variant (normal, holofoil, reverse holo, …) and refreshes daily. `build_pricecharting_map.py` + `fix_mapping.py` link cards to PriceCharting for graded (PSA/CGC/BGS) prices.
4. **Feature extraction**: `build_embeddings.py` encodes every image with CLIP ViT-H-14 (`laion2b_s32b_b79k`; open_clip preprocessing: resize to 224 px, centre crop, normalise; fp16 on GPU), L2-normalises, and builds a flat inner-product FAISS index. `build_slab_embeddings.py` does the same for slab label crops.
5. **Detector training data**: `collect_frames.py` / `collect_slab_frames.py` grab frames from live Whatnot streams with a hotkey. `annotate_frames.py` / `annotate_slab_frames.py` are 4-corner click tools that save YOLO-OBB labels (`class x1 y1 x2 y2 x3 y3 x4 y4`, normalised). Frames without an auction card are skipped in the tool and used as **negatives** (no label file), so the detector learns to stay quiet.
6. **Splits**: `retrain_yolo.py` / `retrain_slab_yolo.py` shuffle all frames with `random.seed(42)` and hold out 20% for validation. The exact held-out frames are frozen in `configs/splits/` (card: 54 frames, 41 positive / 13 negative; slab: 69 frames, 39 / 30) so evaluation never touches training frames.
7. **Unseen-stream test set and detector v2 frames**: `auto_capture.py` saved frames from 4 streams at 1 frame/s, skipping near-duplicates (1,083 frames). `prelabel.py` drafts boxes with detector v1 and `review_labels.py` confirms or fixes each one by hand; card backs and booster packs are labelled negative. One stream (edgerips) is held out as the test set; `presence.json` marks each frame present/absent by eye, without model output. Its boxes are v1's checked drafts, so box metrics on it favour v1; the frame-level rates are fair to both models. The other three streams went into detector v2's training frames.
8. **Packaging**: `make_data_bundle.py` zips the data and records size + SHA-256 in `configs/data_sources.json`.

---

## Modules and scripts

### Mapped to the project stages

| Stage | Code |
|---|---|
| **Data loading** | `scripts/data/` (TCGCSV + PriceCharting downloaders, price fetchers, DB builder), `scripts/setup/install_data.py`, `pokescanner/pricing/price_db.py` (loads the DB into RAM), live screen capture in `pokescanner/app/scanner.py` |
| **Preprocessing** | `scripts/cleaning/` (product filter, image cleanup, audit); at runtime: oriented crop + perspective warp of the detected card in `pokescanner/detection/card_detector.py`, CLAHE + upscale for OCR in `pokescanner/recognition/slab_ocr.py` |
| **Feature extraction** | `pokescanner/recognition/clip_encoder.py` (CLIP ViT-H-14 image embeddings), `scripts/index/` (embedding + FAISS index builders) |
| **Model definition** | YOLOv8n-OBB detectors (`models/card_detector.pt`, `models/card_detector_v2.pt`, `models/slab_detector.pt`, from `yolov8n-obb.pt` in `scripts/training/retrain_*.py`); CLIP model chosen in `configs/settings.json`; nearest-neighbour matchers `pokescanner/recognition/faiss_search.py`, `slab_faiss_search.py` |
| **Model training** | `scripts/training/` (frame collection, annotation, YOLO fine-tuning, TensorRT export) |
| **Evaluation and testing** | `pokescanner/evaluation/` + `scripts/eval/` (recognition robustness, detection and slab accuracy, latency), `tests/` (pytest, runs in CI), `pokescanner/app/demo.py` and `slab_tests.py` (manual checks on images) |

### `pokescanner/` (runtime package)

| Module | What it does |
|---|---|
| `cli.py` | Parses command-line flags and starts the chosen run mode; `main.py` is a shim that calls it |
| `paths.py` | Canonical paths (`PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, …); everything resolves from the repo root |
| `app/scanner.py` | Live loop: DXcam capture → YOLO card/slab detection → CLIP + FAISS → OCR verify → prices → overlay |
| `app/startup.py` | Shared start-up: settings, data checks, model warm-up, card-back injection, background price refresh |
| `app/demo.py` | `--demo`: recognise cards in image files (e.g. `samples/`) |
| `app/slab_tests.py` | `--slab-test`, `--test-slab-prices`: slab label detection, grade OCR and graded prices on images |
| `app/roi.py` | `--select-roi`: draw the capture region over the stream |
| `app/latency.py` | `--log-latency`: per-frame stage timings (capture → overlay painted) written to `output/latency_*.csv` |
| `detection/card_detector.py` | Finds every card in a frame (YOLO-OBB, OpenCV contour fallback), picks the auction card, returns its perspective-corrected crop |
| `recognition/clip_encoder.py` | Loads CLIP (open_clip, fp16 on GPU), encodes images to L2-normalised embeddings |
| `recognition/faiss_search.py` | Top-k cosine-similarity search over the card index |
| `recognition/slab_faiss_search.py` | Classifies a slab label crop into company + label type via its own small FAISS index |
| `recognition/slab_ocr.py` | Reads the grade from a slab label with EasyOCR (CLAHE crop, 2× upscale retry) |
| `pricing/price_db.py` | In-memory card + price lookup from SQLite; best-price rule (holofoil > normal > reverse holo) |
| `pricing/slab_prices.py` | Graded prices and population from PriceCharting, with a 24 h cache; grading-company and grade parsing from slab-label OCR text |
| `pricing/bidding.py` | Max-bid formula `(market − shipping) × 0.82`, used for every price the overlay shows |
| `overlay/server.py` | FastAPI + WebSocket server that pushes results to the browser overlay and serves card images |
| `overlay/static/overlay.html` | The overlay UI (vanilla JS): card, prices, max bid, graded prices, pins |
| `overlay/qt_overlay.py` | Optional transparent always-on-top PyQt6 window that follows the browser showing the stream |
| `evaluation/robustness.py` | Image distortions, card-type classification, stratified sampling and accuracy summaries for the robustness test |
| `evaluation/metrics.py` | Oriented-box IoU, one-to-one matching at IoU ≥ 0.5, miss / false-alarm / precision / recall and 95% Wilson intervals |
| `labeling.py` | Helpers for model-assisted labelling: duplicate skipping, draft boxes, label read/write (used by `auto_capture`, `prelabel`, `review_labels`) |

### `scripts/`

| Script | What it does |
|---|---|
| `update_all.py` | One command for maintenance: new sets → product cleanup → DB → prices → re-index (only if the catalog changed) → audit |
| **setup/** | |
| `check_setup.py` | Setup doctor: checks Python, packages, GPU, data and models; changes nothing |
| `install_data.py` | Downloads (or takes local) data bundles, verifies SHA-256, extracts into `data/` |
| `make_data_bundle.py` | Maintainers: zips the data into bundles and records size + checksum |
| **data/** | |
| `download_all_en.py` | Downloads every English card (names, numbers, 600×825 images, URLs) from TCGCSV, filtering sealed products |
| `download_tcgcsv_jp.py` | Same for TCGplayer's Pokémon Japan category |
| `download_pricecharting_extras.py` | Adds cards missing from TCGplayer (promos, Topps, Korean, …) from PriceCharting |
| `build_db.py` | Builds the SQLite card/price DB from the manifest (`--rebuild` wipes prices) |
| `fetch_tcgcsv_prices.py` | Builds the card ↔ TCGplayer product mapping and fetches daily market prices |
| `refresh_prices.py` | Supplementary prices from the TCGdex API for cards TCGCSV doesn't cover |
| `build_pricecharting_map.py` | Scrapes PriceCharting to map TCGplayer products to PriceCharting IDs (graded prices) |
| `fix_mapping.py` | One-off cleanup of self-pointing entries left by an old scraper bug in that mapping |
| **cleaning/** | |
| `audit_dataset.py` | Counts catalog entries and images by source; lists missing images and PriceCharting gaps |
| `clean_tcg_products.py` | Finds and removes sealed products that slipped into the EN/JP catalog |
| `clean_pc_images.py` | Removes non-card PriceCharting images (name/set keyword filter) and re-crops scans where the card doesn't fill the image |
| `review_pc_images.py` | YOLO triage + keyboard tool to approve/reject PriceCharting images by hand |
| `reset_pc_images.py` | Deletes all PriceCharting extras so they can be re-downloaded with new filters |
| **index/** | |
| `build_embeddings.py` | CLIP embeddings for every card image + FAISS index (`data/embeddings/`) |
| `build_slab_embeddings.py` | CLIP embeddings + FAISS index for the slab label crops |
| **training/** | |
| `collect_frames.py` | Captures stream frames with a hotkey for card-detector training |
| `annotate_frames.py` | 4-corner click tool: YOLO-OBB labels for the auction card; skip = negative |
| `retrain_yolo.py` | Builds the train/val split (seed 42, 20%) and fine-tunes the YOLOv8n-OBB card detector |
| `collect_slab_frames.py` | Captures stream frames for slab-detector training |
| `annotate_slab_frames.py` | 4-corner tool for slab labels |
| `retrain_slab_yolo.py` | Same as `retrain_yolo.py` for the slab label detector |
| `crop_slab_labels.py` | Runs the slab detector on training frames and saves label crops for sorting into `data/slab_labels/` |
| `export_trt.py` | Compiles the YOLO models to TensorRT engines (optional speed-up, GPU-specific) |
| `auto_capture.py` | Saves frames from several tiled streams at a fixed interval, skipping duplicates, frozen and black frames |
| `prelabel.py` | Drafts card boxes on a folder of frames with the current detector → `drafts.json` |
| `review_labels.py` | Keyboard tool to accept, redraw or reject each draft; writes YOLO-OBB labels |
| **eval/** | |
| `robustness.py` | Recognition robustness: top-1/top-5 accuracy of CLIP + FAISS under blur, JPEG, rotation, perspective, low resolution, glare and brightness, split by EN/JP and Pokémon/Trainer → `results/robustness.md` |
| `evaluate_detection.py` | Card detectors v1 and v2 through the scanner's `CardDetector.detect()`: miss / false-alarm rates, precision, recall, mAP → `results/detection_<name>.md` |
| `evaluate_slabs.py` | Slab pipeline against `configs/splits/slab_truth.csv`: label found, company, label type, grade → `results/slab_accuracy.md` |
| `replay_latency.py` | Replays the recognition steps on the val frames, before vs after the fast path → `results/replay_latency.json` |
| `latency_report.py` | Summarises a `--log-latency` CSV into stage medians / p95 and the share under the budget → `results/latency.md` |

### `tests/`

| File | What it covers |
|---|---|
| `test_structure.py` | Repo layout, path contract, config files |
| `test_modules.py` | Package imports, settings, overlay payload + server, lazy imports |
| `test_install_data.py` | Data bundle installer logic |
| `test_data_pipeline.py` | Sealed-product filter, null-name handling, `build_db` rebuild safety, price lookup, audit counts |
| `test_robustness.py` | Distortions, card-type classification, stratified sampling, accuracy summaries |
| `test_bidding.py` | Max-bid formula: margin, shipping, no bid when the market price doesn't cover shipping |
| `test_slab_company.py` | Grading-company detection from slab-label OCR text |
| `test_slab_grades.py` | Grade parsing from slab-label OCR text, including misreads such as `cristine` (Pristine) and `l0` (10) |
| `test_metrics.py` | Oriented-box IoU (identical, disjoint, half-overlapping, rotated), matching, rates, Wilson intervals |
| `test_latency.py` | Latency logging and the fast-path preprocessing |
| `test_labeling.py` | Model-assisted labelling helpers and the review tool's guards |

---

## Known issues and limitations

| Area | Issue |
|---|---|
| Recognition | Reprints that share the exact same scan (for example Japanese deck reprints, or holo and non-holo listings with one photo) can't be told apart from the image alone. They were the only misses on undistorted images in the robustness test (9 of 500). The OCR card-number check was meant to settle them, but at stream resolution it read no number on any of the 41 validation frames, so it is now off by default to save ~50 ms (`configs/settings.json` → `latency`). Reading the number reliably needs a higher-resolution crop. |
| Recognition | Accuracy drops for small, blurred or rotated cards: top-1 is 46% for a card 50 px wide, 63% under heavy blur and 57% at 25° rotation. Trainer and Japanese cards are hit harder than Pokémon and English cards. See [results/robustness.md](results/robustness.md). |
| Recognition | Under distortion, wrong matches score about as high as right ones, so a similarity threshold alone can't flag errors. |
| Detection | The YOLO card detector was trained on English stream frames. It may miss Japanese cards, promos and photos taken outside a stream (it finds no card in the full-resolution phone photos in `samples/`). |
| Detection | On a stream it was never trained on, detector v1 (the one the scanner loads) fired on 10 of 16 frames with no auction card (card walls, booster packs, card backs), so the overlay can show a card that isn't being auctioned. Detector v2 (`models/card_detector_v2.pt`, retrained with frames from three more streams) fires on 1 of 16 but finds the card on only 23 of 39 hard frames (blur, two cards, half hidden) against v1's 36. The scanner still loads v1. See [docs/RESULTS.md](docs/RESULTS.md#new-test-set-edgerips-unseen-stream). |
| Evaluation | Recognition (top-1) on real frames from new streams is not measured: the test set has boxes and present/absent marks but no card identity per frame. Recognition accuracy comes from catalog images with synthetic distortions ([results/robustness.md](results/robustness.md)). The test set's boxes are v1's own drafts checked by eye, so box metrics on it favour v1; compare models with the frame-level rates. |
| Data | 3,889 catalog entries have no image and can't be recognised. New sets are only recognised after `py scripts/update_all.py`. |
| Data | `build_db.py` reads `image_local_path`, but the manifest uses `image_path`, so `cards.image_path` in the database is empty. The overlay falls back to the manifest. |
| Pricing | PriceCharting rate-limits scraping (HTTP 403): graded prices show `Err` until the next scan. Graded variants are fetched for the top match only. |
| Platform | Windows + NVIDIA GPU only (DXGI capture, CUDA). TensorRT engines must be re-exported per GPU and after every YOLO retrain. |
| Detection | The TensorRT card engine runs at 640 px, the plain `.pt` model at 1024 px, so detections differ between machines with and without an engine. Evaluation results state which one was measured. |
| Latency | The fast path skips the full-frame CLIP pass when the crop scores ≥ 0.70. On the validation frames the full frame never won, but a frame where the detector crops the wrong object could now be matched on the crop alone. |
| Latency | Live end-to-end is 152 ms median, over the 100 ms budget. Detect (48 ms) and crop encode (45 ms) dominate; both roughly double next to Chrome's video on the same GPU. Next steps: a smaller CLIP model, or TensorRT for CLIP as already done for YOLO. |

Developer-level TODOs are tracked in [docs/PROGRESS.md](docs/PROGRESS.md#known-issues--todo).

---

## Reproducing the results

Every number in the report comes from a script. Install the data first (`.\setup.ps1`; add `-Training` for the detector frames, `py scripts/setup/install_data.py --test` for the test set). [docs/RESULTS.md](docs/RESULTS.md) has every result with its analysis.

| Result | Command | Data | Output |
|---|---|---|---|
| Unit tests (no GPU, no data) | `pytest` | none | pass/fail; also runs in CI on every push |
| Detector metrics from training (precision, recall, mAP50) | `py scripts/training/retrain_yolo.py` / `retrain_slab_yolo.py` | training bundle | `runs/obb/*/results.csv`; held-out frames listed in `configs/splits/` |
| Detection, v1 vs v2, frozen val split | `py scripts/eval/evaluate_detection.py --name val --frames data/train_frames --labels data/train_labels --split configs/splits/card_detector_val.txt` | training bundle | `results/detection_val.md`, `.json` |
| Detection, v1 vs v2, unseen stream | `py scripts/eval/evaluate_detection.py --name test --frames data/test_unseen/frames --labels data/test_unseen/labels --presence data/test_unseen/presence.json --hard-frames data/test_unseen/hard_frames` | test bundle | `results/detection_test.md`, `.json` |
| Slab accuracy (company, label type, grade) | `py scripts/eval/evaluate_slabs.py` | training bundle | `results/slab_accuracy.md`, `.json` |
| Recognition robustness (blur, JPEG, rotation, perspective, low resolution, glare, brightness; EN/JP, Pokémon/Trainer) | `py scripts/eval/robustness.py` | core bundle | `results/robustness.md`, `.csv`, `_examples.jpg` |
| Recognition-step latency, before vs after the fast path | `py scripts/eval/replay_latency.py` | core + training bundles | `results/replay_latency.json` |
| End-to-end latency on a live stream | `py main.py --log-latency`, then `py scripts/eval/latency_report.py output/latency_*.csv --out results/latency.md` (our run: `results/latency_live_20261218.csv`) | core bundle + a live stream | `results/latency.md` |
| Demo check | `py main.py --demo`, then `samples/IMG_2959.jpeg` | core bundle | Vivillon (ME03: Perfect Order) as #1 |

GPU results were produced on an RTX 5090 Laptop (Windows 11, CUDA 12.8). Timings differ on other GPUs; accuracy should not.

---

## Team and contributions

| Member | Area | Work (pull requests and issues) |
|---|---|---|
| **Faisal Riyaz** ([@FaisalSarang](https://github.com/FaisalSarang)) | Data and pricing | Card image and metadata downloaders, SQLite price database, product filter and dataset audit; Phase 3: recognition robustness test (#18), data pipeline unit tests (#17), README dataset and module sections (#19), demo detector fix (#20), final README and docs pass (#30), final report and presentation |
| **Vineeth Sakhamuru** ([@vineeth-sakhamuru](https://github.com/vineeth-sakhamuru)) | Slab grading and research | Slab label detector training, grade OCR and PriceCharting graded prices, literature survey and evaluation plan; Phase 3: grade-parser fixes (#15), max-bid module and tests (#16), evaluation module and results ([#9](https://github.com/jfrancoboeta/team-rocket-pokescanner/issues/9)–[#13](https://github.com/jfrancoboeta/team-rocket-pokescanner/issues/13)) |
| **Juan Franco** ([@jfrancoboeta](https://github.com/jfrancoboeta)) | Recognition and system | YOLO + CLIP + FAISS pipeline, real-time scanner loop, WebSocket overlay, repository structure, setup and data bundles; Phase 3: latency logging and fast path (#21), live latency measurement (#26), model-assisted labelling tools (#23), new-stream test set (#24), detector v2 retrained on new stream frames (#25), README sections (#22) |

Each change went through its own branch and pull request, so `git log` and the [closed pull requests](https://github.com/jfrancoboeta/team-rocket-pokescanner/pulls?q=is%3Apr+is%3Aclosed) show who did what. Phase 3 work is tracked in the [Phase 3 milestone](https://github.com/jfrancoboeta/team-rocket-pokescanner/milestone/1).

---

## Development

```powershell
pip install -r requirements-dev.txt
ruff check .        # syntax errors + undefined names (CI gate)
pytest              # structure + import tests, no GPU/data required
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch/PR conventions and code style.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Some data is missing.` on start | Run `.\setup.ps1` (or `py scripts/setup/install_data.py`), then `check_setup.py` |
| Data download fails / is very slow | Re-run `.\setup.ps1`: downloads resume where they stopped |
| `No access to this private Hugging Face dataset` | The dataset is public; check the network, or download the zips by hand from the dataset page |
| `Server returned a web page, not a file` | The URL in `configs/data_sources.json` isn't a direct link (see [§8](docs/COMMANDS.md#8-data-bundle)) |
| `CUDA not available` / very slow CLIP | A CPU torch got installed: `pip install -r requirements.txt --force-reinstall torch torchvision` |
| `⚠ TRT engine failed … falling back to PyTorch` | Harmless. Engines are GPU-specific; re-export with `py scripts/training/export_trt.py` |
| Overlay shows prices as `N/A` after rebuilding the DB | Run `py scripts/data/fetch_tcgcsv_prices.py` ([why](docs/COMMANDS.md#rebuild-safety)) |
| Graded prices show `Err` | PriceCharting rate-limited you (HTTP 403); it retries on the next scan |
| Scanner says `stream covered → pausing scan` | Another window is over the capture region; bring the stream to the front |
| Card not recognised | Its set may be newer than your data; see [Updating cards](docs/COMMANDS.md#2-new-card-sets-released) |
