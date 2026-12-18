"""
PokéScanner — Dataset Audit

Reads card_manifest.json and checks which images exist on disk.
Reports counts by prefix/language and lists missing images.
Also reports Method B (pc- extras) and Method C (PC-mapped TCGPlayer missing) counts.

Usage:
  py scripts/cleaning/audit_dataset.py                  # Summary only
  py scripts/cleaning/audit_dataset.py --missing         # Print every missing card
  py scripts/cleaning/audit_dataset.py --missing-by-set  # Group missing by set
  py scripts/cleaning/audit_dataset.py --export missing.json  # Export missing list
  py scripts/cleaning/audit_dataset.py --pc-gaps         # Show Method B/C gap counts
"""

import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT    = Path(__file__).resolve().parents[2]
MANIFEST_PATH   = PROJECT_ROOT / "data" / "card_manifest.json"
UNMAPPED_PATH   = PROJECT_ROOT / "data" / "prices" / "unmapped_pricecharting.json"
PC_MAPPING_PATH = PROJECT_ROOT / "data" / "prices" / "pricecharting_mapping.json"
TCGCSV_MAP_PATH = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"


def prefix(card_id: str) -> str:
    if card_id.startswith("en-tcg-"):   return "en-tcg"
    if card_id.startswith("jp-tcg-"):   return "jp-tcg"
    if card_id.startswith("ja-"):       return "ja (TCGdex)"
    if card_id.startswith("pc-"):       return "pc (extras)"
    if card_id.startswith("promos-"):   return "promos"
    return card_id.split("-")[0]


def count_images(manifest: dict, root: Path) -> dict:
    """Count manifest entries whose image exists under root, overall and per source prefix."""
    found = 0
    missing = []
    by_prefix_total   = defaultdict(int)
    by_prefix_found   = defaultdict(int)
    by_prefix_missing = defaultdict(int)

    for card_id, info in manifest.items():
        pfx = prefix(card_id)
        by_prefix_total[pfx] += 1

        img_path = info.get("image_path", "")
        if img_path and (root / img_path).exists():
            found += 1
            by_prefix_found[pfx] += 1
        else:
            by_prefix_missing[pfx] += 1
            missing.append({
                "card_id": card_id,
                "name":    info.get("name", ""),
                "set":     info.get("set_name", ""),
                "path":    img_path,
            })

    return {
        "total": len(manifest),
        "found": found,
        "missing": missing,
        "by_prefix_total": by_prefix_total,
        "by_prefix_found": by_prefix_found,
        "by_prefix_missing": by_prefix_missing,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--missing",         action="store_true", help="Print every missing card")
    parser.add_argument("--missing-by-set",  action="store_true", help="Group missing cards by set")
    parser.add_argument("--export",          type=str, default="", metavar="FILE",
                        help="Export missing card list to a JSON file")
    parser.add_argument("--pc-gaps",         action="store_true",
                        help="Show Method B/C gap counts (unmapped PC + missing TCGPlayer images)")
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        print("  ✗ card_manifest.json not found")
        return

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    counts = count_images(manifest, PROJECT_ROOT)
    total = counts["total"]
    found = counts["found"]
    missing = counts["missing"]
    by_prefix_total = counts["by_prefix_total"]
    by_prefix_found = counts["by_prefix_found"]
    by_prefix_missing = counts["by_prefix_missing"]

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  PokéScanner — Dataset Audit                          ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()
    print(f"  Manifest entries : {total:>7,}")
    print(f"  Images found     : {found:>7,}  ({found/total*100:.1f}%)")
    print(f"  Images missing   : {len(missing):>7,}  ({len(missing)/total*100:.1f}%)")
    print()

    # Per-prefix breakdown
    print(f"  {'Source':<18} {'Total':>7} {'Found':>7} {'Missing':>7} {'Coverage':>9}")
    print(f"  {'-'*18} {'-'*7} {'-'*7} {'-'*7} {'-'*9}")
    for pfx in sorted(by_prefix_total, key=lambda p: -by_prefix_total[p]):
        t = by_prefix_total[pfx]
        f_ = by_prefix_found[pfx]
        m = by_prefix_missing[pfx]
        pct = f_ / t * 100 if t else 0
        print(f"  {pfx:<18} {t:>7,} {f_:>7,} {m:>7,} {pct:>8.1f}%")
    print()

    if not missing:
        print("  ✓ All images present — nothing missing!")
        return

    if args.missing_by_set:
        by_set = defaultdict(list)
        for c in missing:
            by_set[c["set"]].append(c)
        print(f"  Missing by set ({len(by_set)} sets affected):")
        for set_name in sorted(by_set, key=lambda s: -len(by_set[s])):
            cards = by_set[set_name]
            print(f"    {set_name or '(no set)':50s}  {len(cards):>5,} missing")
        print()

    if args.missing:
        print(f"  Missing cards ({len(missing):,}):")
        for c in missing:
            print(f"    {c['card_id']:50s}  {c['name']}")
        print()

    if args.export:
        out = Path(args.export)
        with open(out, "w") as f:
            json.dump(missing, f, indent=2)
        print(f"  Exported {len(missing):,} missing entries → {out}")

    if args.pc_gaps:
        _report_pc_gaps(manifest)


def _report_pc_gaps(manifest: dict) -> None:
    """Report how many additional cards could be added via Methods B and C."""
    print("  ── PriceCharting Gap Analysis ──────────────────────────")

    # Method B: unmapped PC entries not yet in manifest
    if UNMAPPED_PATH.exists():
        with open(UNMAPPED_PATH) as f:
            unmapped = json.load(f)
        in_manifest = sum(1 for e in unmapped if f"pc-{e['pc_id']}" in manifest)
        already_img = sum(
            1 for e in unmapped
            if f"pc-{e['pc_id']}" in manifest
            and (PROJECT_ROOT / manifest[f"pc-{e['pc_id']}"].get("image_path", "")).exists()
        )
        b_remaining = len(unmapped) - in_manifest
        print(f"  Method B (unmapped PC):")
        print(f"    Total unmapped PC entries : {len(unmapped):>6,}")
        print(f"    Already in manifest       : {in_manifest:>6,}  ({already_img:,} with image)")
        print(f"    Still to download         : {b_remaining:>6,}")
    else:
        print(f"  Method B: {UNMAPPED_PATH.name} not found")

    # Method C: PC-mapped TCGPlayer cards with missing images
    if PC_MAPPING_PATH.exists() and TCGCSV_MAP_PATH.exists():
        with open(PC_MAPPING_PATH) as f:
            pc_map = json.load(f)
        with open(TCGCSV_MAP_PATH) as f:
            tcgcsv_map = json.load(f)
        pid_to_cardid = {str(v["productId"]): k for k, v in tcgcsv_map.items()}
        c_missing = c_total = 0
        for pid in pc_map:
            card_id = pid_to_cardid.get(pid)
            if not card_id:
                continue
            c_total += 1
            info = manifest.get(card_id, {})
            img = info.get("image_path", "")
            if not img or not (PROJECT_ROOT / img).exists():
                c_missing += 1
        print(f"  Method C (PC-mapped TCGPlayer with missing image):")
        print(f"    PC-mapped cards in manifest   : {c_total:>6,}")
        print(f"    Missing image (need re-dl)    : {c_missing:>6,}")
    else:
        print(f"  Method C: mapping files not found")
    print()


if __name__ == "__main__":
    main()
