"""
PokéScanner — Build the data bundles (maintainers)

Packs the large, git-ignored data into zip files for sharing (Hugging Face, GitHub
Releases, Google Drive...) and records their size + SHA-256 in configs/data_sources.json.
Archive entries start with data/..., so collaborators extract at the repo root
(or run scripts/setup/install_data.py).

  pokescanner-data-core.zip      required to run the scanner (~6.8 GB)
  pokescanner-data-training.zip  optional, raw YOLO annotation frames (~0.6 GB)
  pokescanner-data-test.zip      optional, unseen-stream test set (data/test_unseen)

Already-compressed files (images, .npy, .bin) are stored, text/db is deflated.

Usage:
  py scripts/setup/make_data_bundle.py                 # both bundles → dist/
  py scripts/setup/make_data_bundle.py --core-only
  py scripts/setup/make_data_bundle.py --only test
  py scripts/setup/make_data_bundle.py --out D:/share
"""
import sys
import json
import hashlib
import argparse
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "data_sources.json"

STORE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".npy", ".bin"}

BUNDLES = {
    "pokescanner-data-core.zip": [
        "data/card_images",
        "data/card_manifest.json",
        "data/embeddings",
        "data/prices/pokescanner.db",
        "data/prices/pricecharting_mapping.json",
        "data/prices/tcgcsv_mapping.json",
        "data/prices/unmapped_pricecharting.json",
        "data/prices/slab_price_cache.json",
        "data/prices/last_refresh.txt",
    ],
    "pokescanner-data-training.zip": [
        "data/train_frames",
        "data/train_labels",
        "data/slab_training",
    ],
    "pokescanner-data-test.zip": [
        "data/test_unseen",
    ],
}


def _iter_files(rel: str):
    p = PROJECT_ROOT / rel
    if p.is_file():
        yield p
    elif p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.name != ".gitkeep":
                yield f
    else:
        print(f"  ⚠ missing, skipped: {rel}")


def build(name: str, items: list[str], out_dir: Path) -> None:
    dst = out_dir / name
    tmp = dst.with_suffix(".zip.part")
    n = 0
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for rel in items:
            for f in _iter_files(rel):
                ct = zipfile.ZIP_STORED if f.suffix.lower() in STORE_EXT else zipfile.ZIP_DEFLATED
                zf.write(f, f.relative_to(PROJECT_ROOT).as_posix(), compress_type=ct)
                n += 1
                if n % 5000 == 0:
                    print(f"    {name}: {n:,} files...", flush=True)
    tmp.replace(dst)
    print(f"  ✓ {name}: {n:,} files, {dst.stat().st_size / 1e9:.2f} GB")
    _record(dst)


def _record(zip_path: Path) -> None:
    """Write size + sha256 into configs/data_sources.json (URLs are left untouched)."""
    h = hashlib.sha256()
    with open(zip_path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for spec in cfg["bundles"].values():
        if spec["file"] == zip_path.name:
            spec["size_bytes"] = zip_path.stat().st_size
            spec["sha256"] = h.hexdigest()
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"    sha256 {h.hexdigest()[:16]}… recorded in {CONFIG_PATH.relative_to(PROJECT_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Build PokéScanner data bundles")
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT / "dist"))
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--only", choices=[n.split("-")[-1].removesuffix(".zip") for n in BUNDLES],
                        help="Build one bundle (core, training or test)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in BUNDLES.items():
        if args.core_only and "core" not in name:
            continue
        if args.only and not name.endswith(f"-{args.only}.zip"):
            continue
        build(name, items, out_dir)
    print(f"\n  Upload the zip(s) in {out_dir}, paste each URL into configs/data_sources.json, and commit it.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
