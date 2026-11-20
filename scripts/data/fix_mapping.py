# -*- coding: utf-8 -*-
"""
PokéScanner -- PriceCharting Mapping Cleanup

Run ONCE after build_pricecharting_map.py finishes.

Fixes two problems left by the scraper bug where the TCGPlayer ID regex
fallback bled across HTML table rows and captured the PriceCharting ID
instead — making entries self-pointing (key == pricecharting_id).

What this script does:
  1. Finds all self-pointing entries (str(entry["pricecharting_id"]) == key)
  2. For each, tries to attach it as a variant under a real parent card
     (same set slug + same card number → look up the parent's TCGPlayer key)
  3. Entries that can't find a parent go into unmapped_pricecharting.json
  4. Self-pointing entries are removed from the main mapping
  5. Prints a full report

Usage:
  py scripts/data/fix_mapping.py [--dry-run]
"""

import json
import re
import argparse
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT   = Path(__file__).resolve().parents[2]
MAPPING_PATH   = PROJECT_ROOT / "data" / "prices" / "pricecharting_mapping.json"
UNMAPPED_PATH  = PROJECT_ROOT / "data" / "prices" / "unmapped_pricecharting.json"


# ── Helpers (duplicated from build_pricecharting_map.py so this script is self-contained) ──

VARIANT_TYPE_MAP = [
    # ── Holo variants (most specific first) ───────────────────────────────────
    (re.compile(r'reverse[\s\-]?holo',            re.I), "reverse_holo"),
    (re.compile(r'mirror[\s\-]?holo',             re.I), "mirror_holo"),
    (re.compile(r'cosmos[\s\-]?holo',             re.I), "cosmos_holo"),
    (re.compile(r'galaxy[\s\-]?holo',             re.I), "galaxy_holo"),
    (re.compile(r'cracked[\s\-]?ice[\s\-]?holo',  re.I), "cracked_ice_holo"),
    (re.compile(r'cracked[\s\-]?ice',             re.I), "cracked_ice"),
    (re.compile(r'rainbow[\s\-]?foil',            re.I), "rainbow_foil"),
    (re.compile(r'rainbow[\s\-]?rare',            re.I), "rainbow_rare"),
    (re.compile(r'\bholo\b',                       re.I), "holo"),
    # ── Foil / surface variants ────────────────────────────────────────────────
    (re.compile(r'\bfoil\b',                       re.I), "foil"),
    (re.compile(r'\btekno\b',                      re.I), "tekno"),
    (re.compile(r'\bsparkle\b',                    re.I), "sparkle"),
    (re.compile(r'\bspectra\b',                    re.I), "spectra"),
    (re.compile(r'\brainbow\b',                    re.I), "rainbow"),
    # ── Ball variants ──────────────────────────────────────────────────────────
    (re.compile(r'master[\s\-]?ball',             re.I), "master_ball"),
    (re.compile(r'poke[\s\-]?ball',               re.I), "poke_ball"),
    # ── Art / rarity variants ──────────────────────────────────────────────────
    (re.compile(r'trainer[\s\-]?gallery',         re.I), "trainer_gallery"),
    (re.compile(r'alternate[\s\-]?art',           re.I), "alternate_art"),
    (re.compile(r'full[\s\-]?art',                re.I), "full_art"),
    (re.compile(r'secret[\s\-]?rare',             re.I), "secret_rare"),
    (re.compile(r'hyper[\s\-]?rare',              re.I), "hyper_rare"),
    (re.compile(r'no[\s\-]?rarity',               re.I), "no_rarity"),
    (re.compile(r'no[\s\-]?number',               re.I), "no_number"),
    (re.compile(r'no[\s\-]?symbol',               re.I), "no_symbol"),
    # ── Print run / era variants ───────────────────────────────────────────────
    (re.compile(r'1st[\s\-]?edition',             re.I), "first_edition"),
    (re.compile(r'shadowless',                     re.I), "shadowless"),
    (re.compile(r'blue[\s\-]?back',               re.I), "blue_back"),
    (re.compile(r'green[\s\-]?back',              re.I), "green_back"),
    (re.compile(r'\bjumbo\b|\boversized\b',        re.I), "jumbo"),
    (re.compile(r'box[\s\-]?topper',              re.I), "box_topper"),
    (re.compile(r'tin[\s\-]?topper',              re.I), "tin_topper"),
    # ── Promo / event variants ─────────────────────────────────────────────────
    (re.compile(r'gold[\s\-]?stamp',              re.I), "gold_stamp"),
    (re.compile(r'prerelease[\s\-]?staff',        re.I), "prerelease_staff"),
    (re.compile(r'\bprerelease\b',                re.I), "prerelease"),
    (re.compile(r'\bstaff\b',                     re.I), "staff"),
    (re.compile(r'\bstamped\b',                   re.I), "stamped"),
    (re.compile(r'prize[\s\-]?pack',              re.I), "prize_pack"),
    (re.compile(r'professor[\s\-]?program',       re.I), "professor_program"),
    (re.compile(r'pokemon[\s\-]?center',          re.I), "pokemon_center"),
    (re.compile(r'pokemon[\s\-]?league',          re.I), "pokemon_league"),
    (re.compile(r'league[\s\-]?promo',            re.I), "league_promo"),
    (re.compile(r'play[\s\-]?pokemon',            re.I), "play_pokemon"),
    (re.compile(r'gym[\s\-]?promo',               re.I), "gym_promo"),
    (re.compile(r'\bcorocoro\b',                  re.I), "corocoro"),
    (re.compile(r'eb[\s\-]?games',                re.I), "eb_games"),
    (re.compile(r'toys[\s\-]?r[\s\-]?us',         re.I), "toys_r_us"),
    (re.compile(r'trainer[\s\-]?deck',            re.I), "trainer_deck"),
    (re.compile(r'regional[\s\-]?championship',   re.I), "regional_championship"),
    (re.compile(r'worlds?',                        re.I), "worlds"),
    (re.compile(r'championship',                   re.I), "championship"),
    # ── Condition / print errors ───────────────────────────────────────────────
    (re.compile(r'\bmisprint\b|\bmiscut\b',        re.I), "misprint"),
    (re.compile(r'\bcorrected\b',                  re.I), "corrected"),
    (re.compile(r'\berror\b',                      re.I), "error"),
    (re.compile(r'\bstars?\b',                     re.I), "stars"),
    (re.compile(r'\bleague\b',                     re.I), "league"),
    (re.compile(r'\bpromo\b',                      re.I), "promo"),
]


_SPACE_BEFORE = re.compile(r'(?<=[^\s])(Pokemon\b)', re.I)


def fix_name_spacing(name: str) -> str:
    """Insert a space before 'Pokemon' when one is missing.

    Scraper omitted the separator between card name/number and 'Pokemon'
    (the publisher token that starts the set field), e.g.:
      'Charizard #23Pokemon Promo'  →  'Charizard #23 Pokemon Promo'
      'Ancient MewPokemon Promo'    →  'Ancient Mew Pokemon Promo'
    Uses a lookbehind so 'Pokemon' already preceded by a space is untouched.
    Preserves original capitalisation of the match.
    """
    return _SPACE_BEFORE.sub(r' \1', name)


def extract_variant_type(name: str) -> str | None:
    for pattern, variant_type in VARIANT_TYPE_MAP:
        if pattern.search(name):
            return variant_type
    return None


def base_card_number(name: str) -> str | None:
    m = re.search(r"#(\d+[A-Za-z/\-]*)", name)
    return m.group(1) if m else None


def base_card_name(name: str) -> str | None:
    """Extract the base card name — everything before the card number or 'Pokemon' publisher token.

    Examples:
      'Choice Belt #176 Pokemon Paldea Evolved'  → 'Choice Belt'
      'Pikachu [Holo] #25 Pokemon Base Set'      → 'Pikachu'
      'Ancient Mew Pokemon Promo'                → 'Ancient Mew'
    """
    # Strip bracketed variant tags first
    clean = re.sub(r'\s*\[[^\]]*\]', '', name).strip()
    # Take everything before the first card number or 'Pokemon' publisher token
    m = re.match(r'^(.+?)(?:\s+#|\s+Pokemon\b)', clean, re.I)
    if m:
        return m.group(1).strip() or None
    return None


def set_slug_from_url(url: str) -> str | None:
    m = re.search(r"/game/([^/]+)/", url)
    return m.group(1) if m else None


def _add_variant(mapping: dict, base_key: str, variant_type: str, pc_id: int, name: str, url: str) -> bool:
    if base_key not in mapping:
        return False
    entry = mapping[base_key]
    if "variants" not in entry:
        entry["variants"] = {}
    key = variant_type
    if key in entry["variants"]:
        key = f"{variant_type}_{pc_id}"
    entry["variants"][key] = {"pricecharting_id": pc_id, "name": name, "url": url}
    return True


# ── Main cleanup logic ──

def build_parent_index(mapping: dict) -> tuple[dict, dict]:
    """Build two parent lookup indexes from clean (non-self-pointing) entries.

    Primary   : (set_slug, card_number)         → tcgplayer_key
    Secondary : (card_name_lower, card_number)  → tcgplayer_key
      The secondary index matches across different set slugs — handles variants
      that PriceCharting lists under a different set (e.g., World Championships
      promos whose parent card is in the original expansion set).
    """
    primary:   dict[tuple[str, str], str] = {}
    secondary: dict[tuple[str, str], str] = {}

    for key, entry in mapping.items():
        if not isinstance(entry, dict):
            continue
        pc_id = entry.get("pricecharting_id")
        if pc_id is not None and str(pc_id) == key:
            continue
        url  = entry.get("url", "")
        name = entry.get("name", "")
        slug = set_slug_from_url(url)
        num  = base_card_number(name)
        cname = base_card_name(name)

        if slug and num:
            primary[(slug, num)] = key
        if cname and num:
            secondary[(cname.lower(), num)] = key

    return primary, secondary


def main():
    parser = argparse.ArgumentParser(description="Fix self-pointing entries in pricecharting_mapping.json")
    parser.add_argument("--dry-run", action="store_true", help="Report only, don't write files")
    args = parser.parse_args()

    if not MAPPING_PATH.exists():
        print("  ✗ mapping not found:", MAPPING_PATH)
        return

    print("  Loading mapping...", flush=True)
    with open(MAPPING_PATH) as f:
        mapping: dict = json.load(f)
    print(f"  Loaded {len(mapping):,} entries")

    # Load existing unmapped list so we don't lose previously moved entries
    unmapped: list[dict] = []
    if UNMAPPED_PATH.exists():
        with open(UNMAPPED_PATH) as f:
            unmapped = json.load(f)
        print(f"  Existing unmapped_pricecharting.json: {len(unmapped)} entries")

    existing_unmapped_urls = {e["url"] for e in unmapped}

    # ── Step 0: Fix missing space before "Pokemon" in all names ──────────────
    spacing_fixed = 0
    for entry in mapping.values():
        if not isinstance(entry, dict):
            continue
        old = entry.get("name", "")
        new = fix_name_spacing(old)
        if new != old:
            entry["name"] = new
            spacing_fixed += 1
        for var in entry.get("variants", {}).values():
            if isinstance(var, dict):
                old = var.get("name", "")
                new = fix_name_spacing(old)
                if new != old:
                    var["name"] = new
                    spacing_fixed += 1
    print(f"  Name spacing fixed  : {spacing_fixed:,} entries")

    # ── Step 1: Find self-pointing entries ──
    self_pointing = {
        k: v for k, v in mapping.items()
        if isinstance(v, dict) and v.get("pricecharting_id") is not None
        and str(v["pricecharting_id"]) == k
    }
    print(f"\n  Self-pointing entries found: {len(self_pointing):,}")

    if not self_pointing:
        print("  Nothing to fix.")
        return

    # ── Step 2: Build parent indexes from clean entries ──
    primary_index, secondary_index = build_parent_index(mapping)
    print(f"  Primary index  : {len(primary_index):,} (set_slug, card#) pairs")
    print(f"  Secondary index: {len(secondary_index):,} (card_name, card#) pairs")

    # ── Step 3: Resolve each self-pointing entry ──
    resolved   = 0
    resolved_secondary = 0
    moved      = 0
    keys_to_delete = []

    for key, entry in self_pointing.items():
        pc_id = entry["pricecharting_id"]
        name  = entry.get("name", "")
        url   = entry.get("url", "")
        slug  = set_slug_from_url(url)
        num   = base_card_number(name)
        cname = base_card_name(name)

        # Primary lookup: same set slug + same card number
        parent_key = primary_index.get((slug, num)) if (slug and num) else None

        # Secondary lookup: same card name + same card number (different set slug)
        if not parent_key and cname and num:
            parent_key = secondary_index.get((cname.lower(), num))

        if parent_key and parent_key in mapping:
            variant_type = extract_variant_type(name) or f"variant_{pc_id}"
            if _add_variant(mapping, parent_key, variant_type, pc_id, name, url):
                keys_to_delete.append(key)
                via = "2°" if not primary_index.get((slug, num)) else "1°"
                resolved += 1
                if via == "2°":
                    resolved_secondary += 1
                print(f"    RESOLVED({via}) {name[:55]}  →  TCG {parent_key} [{variant_type}]")
            else:
                print(f"    FAILED    _add_variant returned False for {name[:60]}")
        else:
            # Can't find parent — move to unmapped
            if url not in existing_unmapped_urls:
                unmapped.append({
                    "pc_id":    pc_id,
                    "name":     name,
                    "url":      url,
                    "card_num": num,
                    "set_slug": slug,
                })
                existing_unmapped_urls.add(url)
                moved += 1
            keys_to_delete.append(key)
            print(f"    UNMAPPED  {name[:60]}")

    # ── Step 4: Remove resolved/moved keys from mapping ──
    for key in keys_to_delete:
        del mapping[key]

    print(f"\n  ── Summary ──")
    print(f"    Self-pointing found       : {len(self_pointing):,}")
    print(f"    Resolved (same set)       : {resolved - resolved_secondary:,}")
    print(f"    Resolved (cross-set name) : {resolved_secondary:,}")
    print(f"    Moved to unmapped         : {moved:,}")
    print(f"    Name spacing fixed        : {spacing_fixed:,}")
    print(f"    Remaining in mapping      : {len(mapping):,}")
    print(f"    Total in unmapped         : {len(unmapped):,}")

    if args.dry_run:
        print("\n  [DRY RUN] No files written.")
        return

    with open(MAPPING_PATH, "w") as f:
        json.dump(mapping, f, indent=2)
    print(f"\n  ✓ Saved {MAPPING_PATH.name}")

    with open(UNMAPPED_PATH, "w") as f:
        json.dump(unmapped, f, indent=2)
    print(f"  ✓ Saved {UNMAPPED_PATH.name} ({len(unmapped)} entries)")


if __name__ == "__main__":
    main()
