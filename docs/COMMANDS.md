# Command Reference

Every maintenance command, grouped by task. Run all commands **from the repository root** with the venv active (`.\.venv\Scripts\Activate.ps1`).

## One command: update everything

```powershell
py scripts/update_all.py                    # new EN + JP sets → cleanup → DB → prices → re-index (only if cards changed) → audit
py scripts/update_all.py --prices-only      # just refresh prices (~1–2 min)
py scripts/update_all.py --pricecharting    # + map new sets on PriceCharting for graded prices (slow, resumable)
py scripts/update_all.py --bundle           # + rebuild the data bundle zips for teammates
py scripts/update_all.py --dry-run          # show the steps without running them
```

Other flags: `--skip-jp`, `--supplementary-prices` (TCGdex prices for cards TCGCSV lacks), `--force-embeddings`. It stops at the first failing step, and every step is safe to re-run. The sections below are the individual steps, for when you want to run one by hand.

| Task | Section |
|---|---|
| Refresh prices | [1. Prices](#1-prices) |
| Add newly released sets | [2. New card sets released](#2-new-card-sets-released) |
| Rebuild the FAISS index | [3. Embeddings / FAISS](#3-embeddings--faiss) |
| Fill gaps from PriceCharting | [4. PriceCharting extras](#4-pricecharting-extras-promos-jp-exclusives-oddities) |
| Audit / clean the dataset | [5. Dataset maintenance](#5-dataset-maintenance) |
| Add slab label types | [6. Slab labels](#6-slab-labels-grading-companies) |
| Retrain the YOLO detectors | [7. Retraining YOLO](#7-retraining-the-yolo-detectors) |
| Share the data | [8. Data bundle](#8-data-bundle) |
| Test without a stream | [9. Test modes](#9-test-modes) |

### What `py main.py` does on its own

| On every start | Not automatic |
|---|---|
| Re-fetches **raw prices** if `data/prices/last_refresh.txt` is older than 24 h (runs `fetch_tcgcsv_prices.py` in the background) | Downloading **new cards / sets** |
| Fetches **graded prices** from PriceCharting on demand, cached 24 h in `slab_price_cache.json` | Rebuilding **embeddings / FAISS** |
| Injects card backs into the FAISS index (in memory) | PriceCharting **ID mapping** for new cards |
| | Retraining / exporting **YOLO** models |

---

## 1. Prices

### Raw card prices (TCGPlayer via TCGCSV)

```powershell
py scripts/data/fetch_tcgcsv_prices.py                  # fetch today's prices for every mapped card
py scripts/data/fetch_tcgcsv_prices.py --build-mapping  # only rebuild card ↔ TCGPlayer product mapping
py scripts/data/fetch_tcgcsv_prices.py --rebuild        # rebuild mapping, then fetch prices
```

- This is the same script the scanner runs automatically every 24 h. Run it manually to force a refresh now (it updates `last_refresh.txt`).
- Use `--rebuild` after adding cards that `download_all_en.py` / `download_tcgcsv_jp.py` didn't map.

### Supplementary prices (TCGdex) for cards TCGCSV doesn't cover

```powershell
py scripts/data/refresh_prices.py                 # all cards NOT in tcgcsv_mapping.json
py scripts/data/refresh_prices.py --set <set_id>  # one set (set_id as stored in card_manifest.json)
py scripts/data/refresh_prices.py --workers 5     # parallelism (default 8)
py scripts/data/refresh_prices.py --limit 50      # quick test
```

### Graded prices (PriceCharting)

Fetched live by the scanner and cached for 24 h in `data/prices/slab_price_cache.json`. To force fresh graded prices, delete that file. A graded price only appears if the card has an entry in `pricecharting_mapping.json` (see [§2 step 6](#2-new-card-sets-released)).

### Rebuild safety

> ⚠ `build_db.py --rebuild` **deletes the whole database, prices included**. Because `last_refresh.txt` still looks fresh, the scanner won't re-fetch for up to 24 h and the overlay shows `N/A`. After any `--rebuild`, always run:
> ```powershell
> py scripts/data/fetch_tcgcsv_prices.py
> ```
> Plain `build_db.py` (no flag) adds/updates cards and **keeps** existing prices. Prefer it.

---

## 2. New card sets released

Downloads skip images that already exist, so re-running only fetches what's new.

```powershell
# 0. See what TCGCSV has (no downloads)
py scripts/data/download_all_en.py --info-only
py scripts/data/download_tcgcsv_jp.py --info-only

# 1. Download new English cards (images + manifest + mapping + prices)
py scripts/data/download_all_en.py

# 2. Download new Japanese cards
py scripts/data/download_tcgcsv_jp.py

# 3. Remove sealed products that slipped in (preview first, then confirm)
py scripts/cleaning/clean_tcg_products.py
py scripts/cleaning/clean_tcg_products.py --confirm

# 4. Add the new cards to the SQLite DB (keeps prices; avoid --rebuild, see above)
py scripts/data/build_db.py

# 5. Make sure every new card has a price
py scripts/data/fetch_tcgcsv_prices.py

# 6. (Optional, for graded prices) map the new set on PriceCharting, then clean up
py scripts/data/build_pricecharting_map.py --set "perfect order"
py scripts/data/fix_mapping.py

# 7. REQUIRED: re-embed so FAISS can recognise the new cards
py scripts/index/build_embeddings.py --test

# 8. Sanity check
py scripts/cleaning/audit_dataset.py
```

Notes:
- **Step 7 is what makes new cards recognisable.** Skipping it means the cards are priced but never matched.
- `download_all_en.py` replaces all `en-tcg-*` manifest entries and keeps everything else (`jp-tcg-*`, `pc-*`, promos).
- Extra TCGCSV categories: `py scripts/data/download_all_en.py --list-categories`, then `--extra-categories 22,57`.
- `build_pricecharting_map.py --set` filters by a case-insensitive substring of the PriceCharting set name or slug. Without `--set`, it resumes the full crawl from `data/prices/pricecharting_progress.json`. It's slow by design (3 workers, Cloudflare backoff). `--stats` prints coverage, `--test` does a dry sample.
- When done, rebuild and re-upload the data bundle ([§8](#8-data-bundle)) so collaborators get the new sets.

---

## 3. Embeddings / FAISS

```powershell
py scripts/index/build_embeddings.py                    # full re-embed of every card image (model from settings.json)
py scripts/index/build_embeddings.py --test             # + self-retrieval accuracy test
py scripts/index/build_embeddings.py --skip-embeddings  # rebuild FAISS only from existing clip_embeddings.npy
py scripts/index/build_embeddings.py --batch-size 64    # lower if you run out of VRAM (default 128)
py scripts/index/build_embeddings.py --model ViT-L-14 --pretrained <tag>   # experiment with another CLIP
```

- Writes `data/embeddings/{clip_embeddings.npy, faiss_index.bin, card_id_index.json, model_info.json}`.
- It is a full rebuild, not incremental: expect tens of minutes for ~57k cards on a high-end GPU.
- Re-run after **any** change to card images or the manifest (new sets, cleanups, PC extras, manual reviews).
- If you change the CLIP model, also change `configs/settings.json → recognition.clip_model / clip_pretrained`, because the scanner must encode with the same model.

---

## 4. PriceCharting extras (promos, JP exclusives, oddities)

Cards with no TCGPlayer listing are pulled from PriceCharting as `pc-*` entries.

```powershell
py scripts/data/download_pricecharting_extras.py             # Method B + C
py scripts/data/download_pricecharting_extras.py --method-b  # unmapped PC cards → new pc-* entries
py scripts/data/download_pricecharting_extras.py --method-c  # re-download missing images for mapped cards
py scripts/data/download_pricecharting_extras.py --dry-run
```

Bad PriceCharting IDs can be blocked in `data/prices/pc_blocklist.json` (committed to git). After changes run `build_db.py` and `build_embeddings.py`.

---

## 5. Dataset maintenance

```powershell
# Audit: counts per prefix, missing images
py scripts/cleaning/audit_dataset.py
py scripts/cleaning/audit_dataset.py --missing-by-set
py scripts/cleaning/audit_dataset.py --pc-gaps
py scripts/cleaning/audit_dataset.py --export missing.json

# Remove sealed products from TCGPlayer downloads
py scripts/cleaning/clean_tcg_products.py --show
py scripts/cleaning/clean_tcg_products.py --check-all-products-being-removed
py scripts/cleaning/clean_tcg_products.py --confirm

# PC extras: crop correction + garbage removal, then manual review UI
py scripts/cleaning/clean_pc_images.py --audit
py scripts/cleaning/clean_pc_images.py               # fix crops + remove garbage
py scripts/cleaning/review_pc_images.py              # Tkinter reviewer (Y keep / N delete / C crop / R manual)
py scripts/cleaning/review_pc_images.py --resume

# Nuke all pc-* entries (before re-running download_pricecharting_extras with new filters)
py scripts/cleaning/reset_pc_images.py
py scripts/cleaning/reset_pc_images.py --confirm
```

Anything that deletes or edits images is a dataset change: finish with `build_db.py` + `build_embeddings.py`.

---

## 6. Slab labels (grading companies)

Slab company/label-type recognition is a separate small FAISS index over label photos in `data/slab_labels/<COMPANY>/<label_type>/` (committed to git, listed in `data/slab_manifest.json`).

```powershell
py scripts/index/build_slab_embeddings.py --summary   # image count per label type
py scripts/index/build_slab_embeddings.py --test      # rebuild + self-retrieval test
```

To add examples or a new label type:
1. Collect frames: `py scripts/training/collect_slab_frames.py` (F4 captures).
2. Auto-crop labels: `py scripts/training/crop_slab_labels.py` (writes to `data/slab_labels/unsorted/`; `--conf 0.3` for more crops).
3. Drag crops into the right `data/slab_labels/<COMPANY>/<label_type>/` folder. For a new type, add it to `slab_manifest.json`.
4. `py scripts/index/build_slab_embeddings.py --test`.

---

## 7. Retraining the YOLO detectors

Needs `pokescanner-data-training.zip` (raw frames + labels), or frames you collect yourself.

**Card detector**
```powershell
py scripts/training/collect_frames.py         # F2 capture, F4 quit (--select-roi to re-draw)
py scripts/training/annotate_frames.py        # click 4 corners of the auction card
py scripts/training/retrain_yolo.py --build-only   # build data/yolo_real_dataset/ only
py scripts/training/retrain_yolo.py           # build + fine-tune → models/card_detector.pt
```

**Slab label detector**
```powershell
py scripts/training/collect_slab_frames.py
py scripts/training/annotate_slab_frames.py
py scripts/training/retrain_slab_yolo.py --build-only
py scripts/training/retrain_slab_yolo.py      # → models/slab_detector.pt
```

Options: `--epochs` (150), `--batch-size`, `--img-size` (1024). Run outputs go to `runs/` (git-ignored).

**Collecting a lot of training frames (model-assisted)**

Watch several streams at once (tiled windows, or long recorded breaks/auctions) and let the tools do the clicking:

```powershell
py scripts/training/auto_capture.py --select-regions     # once: draw one box per stream tile
py scripts/training/auto_capture.py --minutes 60          # saves new, non-duplicate frames from every tile (F9 pause, F10 stop)
py scripts/training/prelabel.py data/auto_frames/<session>                 # current detector drafts a box per frame
py scripts/training/review_labels.py data/auto_frames/<session> --auto-accept 0.85 --order conf
py scripts/training/review_labels.py data/auto_frames/<session> --export-to-training
```

- Review keys: Enter accept, N no auction card, R redraw (4 clicks), D discard, B back, Q quit (resumable).
- `--auto-accept 0.85`: on the 54 held-out validation frames, every draft at confidence ≥ 0.85 was right (39/39, median IoU 0.93 with the hand label), and every "no card" draft too (11/11). The only wrong drafts were low-confidence boxes on frames with no auction card. Spot-check auto-accepted frames from new streamers.
- **Test sets:** use `--test` (no auto-accept, every frame checked). The drafts come from the model being evaluated, so accepting them unseen would grade it against its own answers.

**Then re-export TensorRT** (the old `.engine` no longer matches the new `.pt`):
```powershell
pip install tensorrt
py scripts/training/export_trt.py             # both (--card-only / --slab-only)
```

`.engine` files are tied to your GPU + TensorRT version and are git-ignored; every collaborator exports their own.

---

## 8. Data bundle

Collaborators get the data automatically from `.\setup.ps1`, which downloads the URLs in `configs/data_sources.json`.

### Collaborator commands

```powershell
py scripts/setup/install_data.py              # download (asks y/N) + verify + extract the core bundle
py scripts/setup/install_data.py --training   # + optional YOLO training data
py scripts/setup/install_data.py --yes        # no prompt
py scripts/setup/install_data.py --force      # reinstall even if up to date
py scripts/setup/install_data.py --keep-zip   # keep the downloaded zip in dist/
py scripts/setup/install_data.py D:\path\pokescanner-data-core.zip   # install a zip you already have
py scripts/setup/check_setup.py               # verify everything
```

The installer skips bundles that are already installed. It records the installed version in `data/.bundle-<name>.json`, so when the maintainer publishes a new bundle (new checksum), the next `setup.ps1` offers the update. If a zip with the right name is already in `dist/`, the repo root or `~/Downloads`, it's used instead of downloading.

### Publishing a new bundle (maintainer)

```powershell
py scripts/setup/make_data_bundle.py          # → dist/*.zip, writes size + sha256 into configs/data_sources.json
py scripts/setup/make_data_bundle.py --core-only
```

1. Upload the zip(s) to a host (below).
2. Paste each **direct-download** URL into `configs/data_sources.json → bundles.<name>.url`.
3. Commit `configs/data_sources.json` (URL + size + sha256 together). The new checksum is what tells collaborators' setup that an update exists.

### Dataset access (current setup)

The bundles live in a **public** Hugging Face dataset owned by the [team-rocket-pokescanner](https://huggingface.co/team-rocket-pokescanner) organization: [`team-rocket-pokescanner/pokescanner-data`](https://huggingface.co/datasets/team-rocket-pokescanner/pokescanner-data). Anyone can download it, so `.\setup.ps1` needs no account or token. Uploading a new bundle needs write access to the organization (see *Uploading to Hugging Face* below).

Private hosting still works, which is how the dataset was shared before it was made public: the installer sends a saved Hugging Face token if there is one (`hf auth login` inside the venv, or the `HF_TOKEN` environment variable), and if a download is refused (401/403) it asks once for a **Read** token from https://huggingface.co/settings/tokens and saves it like `hf auth login`.

`--yes` (non-interactive) never prompts; on a refused download it uses the saved login or `HF_TOKEN`, or fails with instructions.

### Where to host

| Host | Free limits | Notes |
|---|---|---|
| **Hugging Face Datasets** (recommended) | Public repos free, files up to 50 GB, no bandwidth cap | Direct links + resume. URL: `https://huggingface.co/datasets/<user>/<repo>/resolve/main/pokescanner-data-core.zip` |
| GitHub Releases | 2 GB per file | Core bundle (6.8 GB) would need splitting; not supported by the installer yet |
| Google Drive | 15 GB account storage | Works via `gdown` (share link, "Anyone with the link"). Large public files often hit Drive's 24 h download quota ("Too many users…"), so it's the least reliable option |
| Dropbox / S3 / R2 / own server | varies | Any direct link works (Dropbox: end the URL with `?dl=1`) |

Uploading to Hugging Face:
```powershell
pip install -U huggingface_hub
hf auth login
hf upload <user>/pokescanner-data dist/pokescanner-data-core.zip pokescanner-data-core.zip --repo-type dataset
hf upload <user>/pokescanner-data dist/pokescanner-data-training.zip pokescanner-data-training.zip --repo-type dataset
```
(Older `huggingface_hub` versions call the command `huggingface-cli` instead of `hf`.)

---

## 9. Test modes

```powershell
py main.py --demo                                # type image paths, e.g. samples/IMG_2959.jpeg
py main.py --slab-test                           # slab YOLO + FAISS on image files
py main.py --test-slab-prices samples/IMG_2959.jpeg
pytest                                           # GPU-free structural tests
ruff check .                                     # CI lint gate
```

Debug crops are written to `output/debug/`, `output/slab_debug/`, `output/slab_price_debug/`.

---

## 10. Latency

```powershell
py main.py --log-latency                                   # live scan, one CSV row per frame → output/latency_<time>.csv
py scripts/eval/latency_report.py output/latency_*.csv     # median / p95 per stage and end to end, share under 100 ms
py scripts/eval/latency_report.py before.csv --compare after.csv --out results/latency.md
py scripts/eval/replay_latency.py                          # offline before/after of the recognition steps on the frozen val frames
```

- **End-to-end** = frame grabbed → overlay has painted the update (the overlay replies `rendered` over the WebSocket). Only frames that change the overlay have it; every processed frame has the **pipeline** time and the per-stage times.
- The fast path lives in `configs/settings.json` → `latency`: `skip_full_frame_above` (skip the full-frame CLIP pass when the crop scores at least this; `1.01` = always run it, the old behaviour), `ocr_margin_below` (run card-number OCR only when top-1 beats top-2 by less than this; `0` = never, `1` = always, the old behaviour), `fast_resize` (area-downscale frames before CLIP's preprocessing).
- To measure the old behaviour for a before/after comparison: set `1.01`, `1`, `false`, run `--log-latency`, then restore.

