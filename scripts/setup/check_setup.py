"""
PokéScanner — Setup doctor

Verifies Python, dependencies, GPU, data files and models, and prints what to
fix. Safe to run any time; it changes nothing.

Usage:
  py scripts/setup/check_setup.py
"""
import sys
import platform
import importlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# (import name, pip name, required)
DEPS = [
    ("numpy", "numpy", True),
    ("cv2", "opencv-python", True),
    ("PIL", "Pillow", True),
    ("torch", "torch (CUDA build, see requirements.txt)", True),
    ("open_clip", "open-clip-torch", True),
    ("faiss", "faiss-cpu", True),
    ("ultralytics", "ultralytics", True),
    ("easyocr", "easyocr", True),
    ("dxcam", "dxcam", True),
    ("mss", "mss", True),
    ("fastapi", "fastapi", True),
    ("uvicorn", "uvicorn[standard]", True),
    ("pynput", "pynput", True),
    ("httpx", "httpx", True),
    ("bs4", "beautifulsoup4", True),
    ("requests", "requests", True),
    ("aiohttp", "aiohttp", True),
    ("curl_cffi", "curl_cffi", True),
    ("tqdm", "tqdm", True),
    ("PyQt6.QtWebEngineWidgets", "PyQt6 PyQt6-WebEngine (only for --overlay)", False),
    ("tensorrt", "tensorrt (only for TRT engines)", False),
]

DATA_REQUIRED = {
    "Card manifest":   "data/card_manifest.json",
    "CLIP embeddings": "data/embeddings/clip_embeddings.npy",
    "FAISS index":     "data/embeddings/faiss_index.bin",
    "Price database":  "data/prices/pokescanner.db",
}
DATA_OPTIONAL = {
    "Card images (overlay thumbnails)": "data/card_images",
    "PriceCharting mapping (graded)":   "data/prices/pricecharting_mapping.json",
    "Slab FAISS index":                 "data/slab_embeddings/faiss_index.bin",
    "Card backs":                       "data/card_backs",
    "Card detector (YOLO)":             "models/card_detector.pt",
    "Slab detector (YOLO)":             "models/slab_detector.pt",
}

OK, WARN, FAIL = "✓", "⚠", "✗"


def main() -> int:
    problems = 0
    print("\n  ── System ──")
    v = sys.version_info
    py_ok = (3, 11) <= (v.major, v.minor) <= (3, 13)
    print(f"  {OK if py_ok else WARN}  Python {platform.python_version()}"
          + ("" if py_ok else "  (tested on 3.11–3.13)"))
    win = sys.platform == "win32"
    print(f"  {OK if win else FAIL}  OS: {platform.system()} {platform.release()}"
          + ("" if win else "  — live capture needs Windows (DXGI)"))
    problems += not win

    print("\n  ── Python packages ──")
    for mod, pip_name, required in DEPS:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "")
            print(f"  {OK}  {mod} {ver}")
        except Exception as e:
            icon = FAIL if required else WARN
            print(f"  {icon}  {mod} — pip install {pip_name}" + (f"  ({type(e).__name__})" if required else ""))
            problems += required

    print("\n  ── GPU ──")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  {OK}  CUDA {torch.version.cuda} — {torch.cuda.get_device_name(0)}")
        else:
            print(f"  {WARN}  CUDA not available — torch {torch.__version__} is a CPU build or no NVIDIA driver.")
            print("       Reinstall: pip install -r requirements.txt --force-reinstall torch torchvision")
    except Exception:
        print(f"  {FAIL}  torch not importable")

    print("\n  ── Data (from the data bundle, see README) ──")
    for name, rel in DATA_REQUIRED.items():
        exists = (PROJECT_ROOT / rel).exists()
        print(f"  {OK if exists else FAIL}  {name}: {rel}")
        problems += not exists
    for name, rel in DATA_OPTIONAL.items():
        exists = (PROJECT_ROOT / rel).exists()
        print(f"  {OK if exists else WARN}  {name}: {rel}")

    print("\n  ── Notes ──")
    print("  • First run downloads CLIP ViT-H-14 weights (~4 GB) and EasyOCR models (~100 MB).")
    print("  • .engine files are GPU-specific: create them with py scripts/training/export_trt.py.")

    print()
    if problems:
        print(f"  {FAIL}  {problems} problem(s) found — fix the ✗ lines above.\n")
        return 1
    print(f"  {OK}  Ready. Run: py main.py\n")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
