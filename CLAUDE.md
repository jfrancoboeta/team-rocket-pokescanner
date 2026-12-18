# PokéScanner — CLAUDE.md

Real-time Pokémon TCG card scanner for **Whatnot livestreams**. DXcam capture → YOLO card detect → CLIP ViT-H-14 + FAISS → OCR verify → SQLite (TCGPlayer) + PriceCharting (graded) → WebSocket browser overlay. Runs locally on Windows + NVIDIA GPU.

**Primary use-case:** a buyer watching a stream decides whether to bid in a 3-second sudden-death auction. Latency matters more than anything.

## Where things are

- [README.md](README.md): setup and run
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): pipeline, slab system, overlay protocol, data files (**read before changing detection/overlay logic**)
- [docs/COMMANDS.md](docs/COMMANDS.md): every maintenance command (prices, new sets, embeddings, retraining)
- [docs/PROGRESS.md](docs/PROGRESS.md): session log, **abandoned approaches**, known issues

```
main.py                         shim → pokescanner/cli.py
pokescanner/paths.py            PROJECT_ROOT / DATA_DIR / MODELS_DIR / CONFIGS_DIR / SCRIPTS_DIR / OUTPUT_DIR
pokescanner/app/scanner.py      run_scanner(): live loop, all detection + slab logic
pokescanner/app/startup.py      settings, data check, card-back injection, price auto-refresh
pokescanner/app/{demo,slab_tests,roi}.py   other run modes
pokescanner/overlay/server.py   FastAPI + WebSocket; static/overlay.html is the overlay UI
pokescanner/pricing/            price_db.py (SQLite), slab_prices.py (PriceCharting + cache)
pokescanner/recognition/        clip_encoder, faiss_search, slab_faiss_search, slab_ocr (EasyOCR)
scripts/{setup,data,cleaning,index,training}/
```

## Rules

- **Progress reports go in `docs/PROGRESS.md`**: append a dated session entry at the end of each working session. When a plan changes, record what was tried and why it was dropped under *Approaches tried and abandoned*.
- Don't change runtime behaviour as a side effect of refactors. Check with `py main.py --demo` on `samples/*.jpeg` (`IMG_2959.jpeg` → Vivillon, ME03, ≈0.901 by OpenCV fallback; ≈0.87 by YOLO with a TensorRT engine).
- Resolve paths via `pokescanner.paths` / `PROJECT_ROOT`; manifest image paths are root-relative.
- Scripts: `PROJECT_ROOT = Path(__file__).resolve().parents[2]`.
- `ruff check .` and `pytest` must pass (CI).

## Code style

- Python: flat functions inside the `run_scanner()` closure (not classes). State in `[value]` one-element lists for nonlocal mutation.
- Background tasks via `_pc_executor` (ThreadPoolExecutor, 4 workers); every task checks `_scan_counter[0] != scan_id` at the start and between steps.
- No comments unless the WHY is non-obvious. Prefer editing existing code over new abstractions.
- JS: vanilla, single inline `overlay.html`.

## Key constants

```python
SHIPPING_COST = 1.00      # default; F4 / auto-OCR update it
MAX_BID_MARGIN = 0.82     # max bid = (market − shipping) × 0.82; JS SLAB_BID_MARGIN mirrors it
FREEZE_SECS = 5.0
AUTO_OCR_INTERVAL = 30.0  # seller/shipping background OCR
# slab: YOLO conf ≥ 0.52, vote confidence ≥ 0.585, SLAB_MAX_RETRIES = 2, 3-pass accumulator
```

## Gotchas

- `build_db.py --rebuild` wipes prices; run `fetch_tcgcsv_prices.py` afterwards.
- New cards are only recognised after `scripts/index/build_embeddings.py`.
- `.engine` files are GPU-specific and git-ignored; `export_trt.py` again after a YOLO retrain.
- Large data is not in git; `setup.ps1` / `scripts/setup/install_data.py` download it from `configs/data_sources.json`. After changing data: `make_data_bundle.py`, upload, paste the URL, commit the config.
- `torch` / `torchvision` must stay pinned to `+cuXXX` builds in requirements.txt, or pip installs the CPU wheel.
