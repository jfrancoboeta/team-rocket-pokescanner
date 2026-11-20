"""
PokéScanner — Reset all PC extras data

Removes:
  - All data/card_images/pc-* folders and their contents
  - All pc- entries from card_manifest.json

Use this before re-running download_pricecharting_extras.py with updated filters.

Usage:
  py scripts/cleaning/reset_pc_images.py           # Preview what will be deleted
  py scripts/cleaning/reset_pc_images.py --confirm # Actually delete
"""

import sys
import json
import shutil
import argparse
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT  = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
IMAGES_DIR    = PROJECT_ROOT / "data" / "card_images"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true",
                        help="Actually delete (default is preview only)")
    args = parser.parse_args()

    pc_dirs = sorted(IMAGES_DIR.glob("pc-*"))
    img_count = sum(len(list(d.glob("*.jpg"))) for d in pc_dirs)

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    pc_entries = [k for k in manifest if k.startswith("pc-")]

    print()
    print("  PC extras to remove:")
    print(f"    Folders : {len(pc_dirs)}")
    print(f"    Images  : {img_count:,}")
    print(f"    Manifest: {len(pc_entries):,} entries")
    print()

    if not args.confirm:
        print("  (preview only — run with --confirm to delete)")
        return

    for d in pc_dirs:
        shutil.rmtree(d, ignore_errors=True)
    print(f"  Deleted {len(pc_dirs)} pc-* folders ({img_count:,} images)")

    for k in pc_entries:
        del manifest[k]
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Removed {len(pc_entries):,} pc- entries from manifest")
    print(f"  Manifest now: {len(manifest):,} cards")
    print()
    print("  Ready for: py scripts/data/download_pricecharting_extras.py")


if __name__ == "__main__":
    main()
