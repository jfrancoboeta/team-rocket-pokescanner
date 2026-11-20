# Team Rocket: PokeScanner

**Real-time Pokémon TCG card recognition and pricing for Whatnot livestreams.**

PokéScanner watches a region of your screen where a Whatnot stream is playing, identifies the card (or graded slab) the seller is holding, and shows name, market price, graded prices and a **max-bid** in a browser overlay. It is built for 3-second sudden-death auctions, so everything runs locally on your GPU in well under a second.

```
Screen (DXcam) → YOLO card detect → CLIP ViT-H-14 → FAISS top-5 → OCR verify
              → SQLite (TCGPlayer) + PriceCharting (graded) → WebSocket → overlay
```

> Deep dive: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Every command: [docs/COMMANDS.md](docs/COMMANDS.md) · History & lessons: [docs/PROGRESS.md](docs/PROGRESS.md)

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

The card data is in a **private** Hugging Face dataset. Create a free account at https://huggingface.co/join and ask the maintainer to add you to the [team-rocket-pokescanner](https://huggingface.co/team-rocket-pokescanner) organization. Setup will ask for a **Read** token from https://huggingface.co/settings/tokens the first time it downloads.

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
py scripts/setup/install_data.py            # add --training for the YOLO data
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
│   ├── pricing/             SQLite price DB, PriceCharting graded prices
│   └── overlay/             FastAPI/WebSocket server, Qt overlay, static/overlay.html
├── scripts/
│   ├── setup/               check_setup, install_data, make_data_bundle
│   ├── data/                Card downloads, price fetchers, DB builder, PriceCharting mapping
│   ├── cleaning/            Dataset audit + cleanup / manual review tools
│   ├── index/               CLIP embeddings + FAISS index builders (cards, slabs)
│   └── training/            Frame collection, annotation, YOLO retraining, TensorRT export
├── configs/                 settings.json, roi.example.json, streamer_profiles/
├── models/                  card_detector.pt, slab_detector.pt (+ local .engine files)
├── data/                    Committed: slab labels/logos/embeddings, card backs. Rest: data bundle
├── samples/                 Example stream screenshots for --demo
├── output/                  Debug crops written by demo/test modes (git-ignored)
├── docs/                    Architecture, command reference, progress log
└── tests/                   GPU-free smoke tests (run in CI)
```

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
| `No access to this private Hugging Face dataset` | Accept the organization invite, then re-run setup and paste a Read token (or `hf auth login`) |
| `Server returned a web page, not a file` | The URL in `configs/data_sources.json` isn't a direct link (see [§8](docs/COMMANDS.md#8-data-bundle)) |
| `CUDA not available` / very slow CLIP | A CPU torch got installed: `pip install -r requirements.txt --force-reinstall torch torchvision` |
| `⚠ TRT engine failed … falling back to PyTorch` | Harmless. Engines are GPU-specific; re-export with `py scripts/training/export_trt.py` |
| Overlay shows prices as `N/A` after rebuilding the DB | Run `py scripts/data/fetch_tcgcsv_prices.py` ([why](docs/COMMANDS.md#rebuild-safety)) |
| Graded prices show `Err` | PriceCharting rate-limited you (HTTP 403); it retries on the next scan |
| Scanner says `stream covered → pausing scan` | Another window is over the capture region; bring the stream to the front |
| Card not recognised | Its set may be newer than your data; see [Updating cards](docs/COMMANDS.md#2-new-card-sets-released) |
