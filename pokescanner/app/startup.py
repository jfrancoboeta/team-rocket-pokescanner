"""Startup helpers shared by every run mode: settings, data checks, warmup, price refresh."""

import sys
import json
import time
import numpy as np

from pokescanner.paths import PROJECT_ROOT, CONFIGS_DIR, SCRIPTS_DIR


def _warmup_yolo(model, imgsz: int) -> None:
    """Run a single blank inference to force TRT engine initialization at startup."""
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model(dummy, verbose=False)


def load_settings() -> dict:
    settings_path = CONFIGS_DIR / "settings.json"
    if settings_path.exists():
        with open(settings_path) as f:
            return json.load(f)
    return {}


def check_data_ready() -> dict:
    checks = {
        "Card images":     PROJECT_ROOT / "data" / "card_manifest.json",
        "CLIP embeddings": PROJECT_ROOT / "data" / "embeddings" / "clip_embeddings.npy",
        "FAISS index":     PROJECT_ROOT / "data" / "embeddings" / "faiss_index.bin",
        "Price database":  PROJECT_ROOT / "data" / "prices" / "pokescanner.db",
    }
    optional = {
        "YOLO detector":   PROJECT_ROOT / "models" / "card_detector.pt",
    }

    status = {}
    all_ready = True
    for name, path in checks.items():
        exists = path.exists()
        status[name] = exists
        icon = "✓" if exists else "✗"
        print(f"  {icon}  {name}: {path.name}")
        if not exists:
            all_ready = False

    for name, path in optional.items():
        exists = path.exists()
        status[name] = exists
        icon = "✓" if exists else "⚠"
        print(f"  {icon}  {name}: {path.name}" + ("" if exists else " (optional)"))

    return status, all_ready


def inject_card_backs(encoder, searcher):
    """
    Add card back images to the FAISS index as regular entries.
    If the back wins as top match, the scanner knows it's a back.
    """
    import cv2

    backs_dir = PROJECT_ROOT / "data" / "card_backs"
    if not backs_dir.exists():
        return 0

    back_embs = []
    back_ids = []

    for bf in sorted(backs_dir.iterdir()):
        if bf.suffix.lower() in (".png", ".jpg", ".jpeg"):
            img = cv2.imread(str(bf))
            if img is not None:
                emb = encoder.encode(img).reshape(1, -1).astype(np.float32)
                back_embs.append(emb)
                back_ids.append(f"BACK-{bf.stem.upper()}")

    if not back_embs:
        return 0

    # Add to FAISS index
    all_embs = np.vstack(back_embs)
    searcher.index.add(all_embs)
    searcher.card_ids.extend(back_ids)
    searcher.n_cards = len(searcher.card_ids)

    return len(back_ids)


def check_and_refresh_prices(max_age_hours: int = 24):
    """
    Check if prices are stale. If older than max_age_hours,
    refresh in a background thread.
    """
    import threading
    import subprocess

    timestamp_file = PROJECT_ROOT / "data" / "prices" / "last_refresh.txt"

    # Check age
    needs_refresh = True
    if timestamp_file.exists():
        try:
            last_ts = float(timestamp_file.read_text().strip())
            age_hours = (time.time() - last_ts) / 3600
            if age_hours < max_age_hours:
                print(f"    ✓ Prices are fresh ({age_hours:.1f}h old)")
                needs_refresh = False
            else:
                print(f"    ⚠ Prices are stale ({age_hours:.0f}h old — refreshing in background)")
        except (ValueError, OSError):
            print(f"    ⚠ No price timestamp — refreshing in background")
    else:
        print(f"    ⚠ Prices never fetched — refreshing in background")

    if not needs_refresh:
        return

    def _refresh():
        try:
            script = SCRIPTS_DIR / "data" / "fetch_tcgcsv_prices.py"
            if not script.exists():
                return
            result = subprocess.run(
                [sys.executable, "-X", "utf8", str(script)],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            if result.returncode == 0:
                timestamp_file.parent.mkdir(parents=True, exist_ok=True)
                timestamp_file.write_text(str(time.time()))

                print(f"\n  ✓ Price refresh complete!")

                if result.stderr.strip():
                    print(f"  ⚠ Warnings:\n{result.stderr[:500]}")
            else:
                out_tail = result.stdout[-1000:].strip() if result.stdout else ""
                err_full = result.stderr.strip()
                print(f"\n  ⚠ Price refresh failed (exit {result.returncode}):")
                if out_tail:
                    print(f"  stdout (tail):\n{out_tail}")
                if err_full:
                    print(f"  stderr:\n{err_full}")
        except Exception as e:
            print(f"\n  ⚠ Price refresh error: {e}")

    threading.Thread(target=_refresh, daemon=True).start()
