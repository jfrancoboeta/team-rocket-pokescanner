"""
PokéScanner — Remove TCGPlayer Product Images (EN + JP)

Finds en-tcg-* and jp-tcg-* manifest entries that are retail products
(blisters, booster boxes, collections, etc.) and removes them.

Conservative approach — a card is only flagged as a product when:
  1. It had NO card number in TCGCSV (local_id == str(productId) in mapping)
  2. AND its name matches a known product keyword

Cards with a real card number are NEVER touched regardless of name.

Usage:
  py scripts/cleaning/clean_tcg_products.py            # Preview only
  py scripts/cleaning/clean_tcg_products.py --confirm  # Delete files + update manifest
  py scripts/cleaning/clean_tcg_products.py --show     # Print all flagged names
"""

import sys
import json
import re
import argparse
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT    = Path(__file__).resolve().parents[2]
MANIFEST_PATH   = PROJECT_ROOT / "data" / "card_manifest.json"
MAPPING_PATH    = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"
IMAGES_DIR      = PROJECT_ROOT / "data" / "card_images"

NON_CARD_PHRASES = [
    "deck box", "deck case", "card case", "card sleeve", "card box",
    "booster box", "booster bundle", "booster pack",
    "elite trainer box", "elite trainer kit",
    "carrying case", "collector box", "collector chest", "collectors chest",
    "collector's chest", "album box", "hanger box", "poster pack box",
    "gift box", "mystery box", "starter gift box", "pencil case", "cd-rom",
    "build & battle", "build and battle",
    "battle deck", "battle box", "vmax battle box",
    "v battle deck", "premier deck holder",
    "prerelease kit", "pre-release kit",
    "sampling pack", "fun pack", "match battle pack",
    "3 card pack", "trade and play kit",
    "special collection", "premium collection",
    "pin collection", "figure collection",
    "v collection", "gx collection", "vmax collection", "ex collection",
    "tech sticker collection", "back to school",
    "case file", "case file display",
    "special card set", "special set", "starter set",
    "playmat", "binder", "portfolio", "sleeves", "plush",
    "blister", "single pack blister", "checklane blister",
    "mini tin", "mini tins", "bundle",
    "11th movie commemoration set", "battle pack",
    "start deck", "starter deck",
]


def _name_is_product(name: str) -> bool:
    """Name-only product check (only called when we already know there's no card number)."""
    low = name.lower()
    if any(p in low for p in NON_CARD_PHRASES):
        return True
    if re.search(r'\bbox\b', low) and "box topper" not in low:
        return True
    if re.search(r'\btins?\b', low):
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true",
                        help="Actually delete files and update manifest (default is preview)")
    parser.add_argument("--show", action="store_true",
                        help="Print every flagged card name")
    parser.add_argument("--check-all-products-being-removed", action="store_true",
                        help="Print full list of every entry that would be removed, grouped by set")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  PokéScanner — TCGPlayer Product Image Cleaner        ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    with open(MAPPING_PATH) as f:
        mapping = json.load(f)

    # Build: card_id → productId  (only for en/jp TCG entries)
    card_to_pid = {}
    for cid, info in mapping.items():
        if cid.startswith(("en-tcg-", "jp-tcg-")):
            card_to_pid[cid] = info.get("productId")

    flagged = []   # (card_id, name, set_name, image_path)

    for card_id, info in manifest.items():
        if not card_id.startswith(("en-tcg-", "jp-tcg-")):
            continue

        name      = info.get("name") or ""
        local_id  = info.get("local_id", "")
        set_name  = info.get("set_name", "")
        img_path  = info.get("image_path", "")
        pid       = card_to_pid.get(card_id)

        # Safety gate 1: if local_id does NOT equal str(productId),
        # it came from a real card number → never touch it.
        if pid is None or local_id != str(pid):
            continue

        # Safety gate 2: name must match product keywords
        if not _name_is_product(name):
            continue

        flagged.append((card_id, name, set_name, img_path))

    print(f"  Manifest entries scanned : {sum(1 for k in manifest if k.startswith(('en-tcg-','jp-tcg-'))):,}")
    print(f"  Flagged as products      : {len(flagged):,}")

    if not flagged:
        print("\n  Nothing to remove — dataset looks clean.")
        return

    # Breakdown by keyword
    keyword_counts: dict[str, int] = {}
    for _, name, _, _ in flagged:
        low = name.lower()
        matched = next((p for p in NON_CARD_PHRASES if p in low), None)
        if matched is None and re.search(r'\bbox\b', low):
            matched = "box (generic)"
        if matched:
            keyword_counts[matched] = keyword_counts.get(matched, 0) + 1

    print()
    print("  Top matched keywords:")
    for kw, n in sorted(keyword_counts.items(), key=lambda x: -x[1])[:15]:
        print(f"    {kw:<35} {n:>5,}")

    if args.show:
        print(f"\n  All flagged ({len(flagged)}):")
        for cid, name, sn, _ in flagged:
            print(f"    {name[:55]:<55}  |  {sn[:35]}")

    if args.check_all_products_being_removed:
        from collections import defaultdict
        by_set: dict[str, list] = defaultdict(list)
        for cid, name, sn, _ in flagged:
            by_set[sn].append((cid, name))
        print(f"\n  ── Full removal list grouped by set ({len(flagged):,} total) ──")
        for sn in sorted(by_set):
            entries = by_set[sn]
            print(f"\n  [{sn}]  ({len(entries)} items)")
            for cid, name in entries:
                print(f"    {cid:<40}  {name}")
        print()

    if not args.confirm:
        print(f"\n  Preview only — run with --confirm to delete {len(flagged):,} entries.")
        print(f"  Use --show to print all flagged names before confirming.")
        return

    # Delete
    deleted_files = 0
    missing_files = 0
    for card_id, name, _, img_path in flagged:
        if img_path:
            p = PROJECT_ROOT / img_path
            if p.exists():
                p.unlink()
                deleted_files += 1
            else:
                missing_files += 1
        del manifest[card_id]

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n  Deleted {deleted_files:,} image files ({missing_files:,} already missing)")
    print(f"  Removed {len(flagged):,} manifest entries")
    print(f"  Manifest now: {len(manifest):,} cards")
    print()
    print("  Next: py scripts/data/build_db.py --rebuild && py scripts/index/build_embeddings.py")


if __name__ == "__main__":
    main()
