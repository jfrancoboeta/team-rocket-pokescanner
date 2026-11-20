"""
PokéScanner — TCGCSV Price Fetcher

Uses TCGCSV.com (free TCGPlayer price mirror) to get market prices.

Two modes:
  1. Build mapping: match TCGCSV products to our local card database (one-time)
  2. Fetch prices: pull daily prices using the mapping (run daily)

Usage:
  py scripts/data/fetch_tcgcsv_prices.py --build-mapping   # One-time: build card mapping
  py scripts/data/fetch_tcgcsv_prices.py                    # Daily: fetch prices using mapping
  py scripts/data/fetch_tcgcsv_prices.py --rebuild           # Rebuild mapping + fetch prices
"""

import json
import sqlite3
import time
import re
import argparse
from pathlib import Path
from datetime import datetime
from difflib import SequenceMatcher
from datetime import timezone

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
DB_PATH = PROJECT_ROOT / "data" / "prices" / "pokescanner.db"
MAPPING_PATH = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"

API_BASE = "https://tcgcsv.com/tcgplayer"
POKEMON_CATEGORY = 3
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "PokéScanner/1.0"})


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: BUILD MAPPING (one-time)
# ══════════════════════════════════════════════════════════════════════════════

def normalize_set_name(name: str) -> str:
    """Normalize set name for fuzzy matching."""
    name = name.lower().strip()
    # Remove common prefixes/suffixes
    name = re.sub(r'^(swsh\d+|sv\d+|sm\d+|xy\d+|bw\d+|dp\d+|ex\d+):\s*', '', name)
    name = re.sub(r'\s*\(.*?\)\s*', ' ', name)
    name = re.sub(r'[^a-z0-9\s]', '', name)
    name = re.sub(r'\s+', ' ', name).strip()
    return name


def normalize_card_number(number: str) -> str:
    """Extract just the card number, stripping /total and leading zeros."""
    if not number:
        return ""
    # "139/195" -> "139", "TG30" stays "TG30", "GG44" stays "GG44"
    num = number.split("/")[0].strip()
    # Don't strip leading zeros from alpha-prefixed numbers like "001"
    # But do strip from pure numeric
    if num.isdigit():
        num = num.lstrip("0") or "0"
    return num


def fetch_groups():
    """Fetch all Pokemon set groups from TCGCSV."""
    url = f"{API_BASE}/{POKEMON_CATEGORY}/groups"
    resp = SESSION.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", [])


def fetch_products(group_id: int):
    """Fetch all products (cards) for a group."""
    url = f"{API_BASE}/{POKEMON_CATEGORY}/{group_id}/products"
    resp = SESSION.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", [])


def build_mapping():
    """Build a mapping from our card_ids to TCGCSV product IDs."""
    print("\n  ── Building TCGCSV Mapping ──\n")

    # Load our card manifest
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    print(f"  Our cards: {len(manifest):,}")

    # Build lookup: (normalized_set_name, card_number) -> card_id
    our_cards = {}
    our_set_names = {}  # set_id -> set_name
    for card_id, info in manifest.items():
        set_name = info.get("set_name", "")
        local_id = info.get("local_id", "")
        set_id = info.get("set_id", "")

        our_set_names[set_id] = set_name

        # Normalize the local_id
        norm_num = normalize_card_number(local_id)
        norm_set = normalize_set_name(set_name)

        key = (norm_set, norm_num)
        our_cards[key] = card_id

    # Fetch TCGCSV groups
    print(f"  Fetching TCGCSV groups...")
    groups = fetch_groups()
    print(f"  TCGCSV groups: {len(groups)}")

    # Match TCGCSV groups to our sets by fuzzy name matching
    group_matches = {}
    our_norm_sets = list(set(normalize_set_name(n) for n in our_set_names.values()))

    for group in groups:
        g_name = group["name"]
        g_norm = normalize_set_name(g_name)

        best_score = 0
        best_match = None

        for our_norm in our_norm_sets:
            score = SequenceMatcher(None, g_norm, our_norm).ratio()
            if score > best_score:
                best_score = score
                best_match = our_norm

        if best_score >= 0.65:  # Threshold for fuzzy match
            group_matches[group["groupId"]] = {
                "tcgcsv_name": g_name,
                "our_norm_set": best_match,
                "score": best_score,
            }

    print(f"  Matched groups: {len(group_matches)} / {len(groups)}")

    # Now fetch products for each matched group and match to our cards
    mapping = {}  # our_card_id -> {productId, url, tcgplayer_name}
    total_products = 0
    matched_products = 0

    for i, (group_id, group_info) in enumerate(group_matches.items()):
        try:
            products = fetch_products(group_id)
        except Exception as e:
            print(f"  ⚠ Failed to fetch group {group_id}: {e}")
            continue

        total_products += len(products)

        for product in products:
            # Extract card number from extendedData
            card_number = ""
            for ext in product.get("extendedData", []):
                if ext.get("name") == "Number":
                    card_number = ext.get("value", "")
                    break

            norm_num = normalize_card_number(card_number)
            norm_set = group_info["our_norm_set"]

            key = (norm_set, norm_num)

            if key in our_cards:
                card_id = our_cards[key]
                mapping[card_id] = {
                    "productId": product["productId"],
                    "url": product.get("url", ""),
                    "tcgplayer_name": product.get("cleanName", product.get("name", "")),
                    "groupId": group_id,
                    "categoryId": POKEMON_CATEGORY,
                }
                matched_products += 1

        if (i + 1) % 20 == 0 or (i + 1) == len(group_matches):
            print(f"  [{i+1}/{len(group_matches)}] groups processed | "
                  f"{matched_products:,} cards matched so far")

        time.sleep(0.1)  # Be nice to the API

    # Save mapping — preserve JP entries from other categories
    MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Load existing mapping to keep JP entries
    existing = {}
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            existing = json.load(f)

    # Keep non-EN entries (JP cards from download_tcgcsv_jp.py)
    preserved = {k: v for k, v in existing.items() if v.get("categoryId", 3) != 3}
    jp_count = len(preserved)

    # Merge: EN (new) + JP (preserved)
    mapping.update(preserved)

    with open(MAPPING_PATH, "w") as f:
        json.dump(mapping, f, indent=2)

    print(f"\n  ── Mapping Complete ──")
    print(f"  TCGCSV products scanned: {total_products:,}")
    print(f"  EN cards matched:        {matched_products:,}")
    print(f"  JP cards preserved:      {jp_count:,}")
    print(f"  Total mapping:           {len(mapping):,}")
    print(f"  Saved to: {MAPPING_PATH}")

    return mapping


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: FETCH PRICES (daily)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_prices_for_group(category_id: int, group_id: int):
    """Fetch all prices for a group (one request = all cards in set)."""
    url = f"{API_BASE}/{category_id}/{group_id}/prices"
    resp = SESSION.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", [])


def fetch_prices(mapping: dict):
    """Fetch TCGPlayer prices for all mapped cards."""
    print("\n  ── Fetching TCGPlayer Prices via TCGCSV ──\n")

    # Build reverse lookup: productId -> card_id
    # Track (categoryId, groupId) pairs
    product_to_card = {}
    groups_needed = {}  # groupId -> categoryId

    for card_id, info in mapping.items():
        pid = info["productId"]
        gid = info["groupId"]
        cid = info.get("categoryId", 3)  # Default to EN Pokemon
        product_to_card[pid] = card_id
        groups_needed[gid] = cid

    print(f"  Cards in mapping: {len(mapping):,}")
    print(f"  Groups to fetch:  {len(groups_needed)}")
    print()

    # Connect to database
    conn = sqlite3.connect(str(DB_PATH))

    # Ensure prices table exists
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            card_id         TEXT NOT NULL,
            variant         TEXT NOT NULL DEFAULT 'normal',
            source          TEXT NOT NULL DEFAULT 'tcgplayer',
            market_price    REAL,
            low_price       REAL,
            mid_price       REAL,
            high_price      REAL,
            trend_price     REAL,
            last_updated    TEXT,
            PRIMARY KEY (card_id, variant, source)
        )
    """)

    # Also store TCGPlayer URLs in a separate table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tcgplayer_links (
            card_id         TEXT PRIMARY KEY,
            product_id      INTEGER,
            url             TEXT,
            tcgplayer_name  TEXT
        )
    """)
    conn.commit()

    # Save TCGPlayer URLs
    for card_id, info in mapping.items():
        conn.execute("""
            INSERT OR REPLACE INTO tcgplayer_links (card_id, product_id, url, tcgplayer_name)
            VALUES (?, ?, ?, ?)
        """, (card_id, info["productId"], info.get("url", ""), info.get("tcgplayer_name", "")))
    conn.commit()

    # Fetch prices group by group (each request = all cards in a set)
    priced = 0
    errors = 0
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    start_time = time.time()

    for i, (group_id, cat_id) in enumerate(sorted(groups_needed.items())):
        try:
            prices = fetch_prices_for_group(cat_id, group_id)
        except Exception as e:
            errors += 1
            continue

        for price_entry in prices:
            pid = price_entry.get("productId")
            if pid not in product_to_card:
                continue

            card_id = product_to_card[pid]
            sub_type = price_entry.get("subTypeName", "Normal").lower()

            # Map TCGPlayer subtypes to our variant names
            variant_map = {
                "normal": "normal",
                "holofoil": "holofoil",
                "reverse holofoil": "reverseHolofoil",
                "1st edition holofoil": "1stEditionHolofoil",
                "1st edition normal": "1stEditionNormal",
                "unlimited holofoil": "holofoil",
                "unlimited normal": "normal",
            }
            variant = variant_map.get(sub_type, sub_type)

            market = price_entry.get("marketPrice")
            low = price_entry.get("lowPrice")
            mid = price_entry.get("midPrice")
            high = price_entry.get("highPrice")

            if market or low or mid or high:
                conn.execute("""
                    INSERT OR REPLACE INTO prices
                    (card_id, variant, source, market_price, low_price, mid_price, high_price, trend_price, last_updated)
                    VALUES (?, ?, 'tcgplayer', ?, ?, ?, ?, NULL, ?)
                """, (card_id, variant, market, low, mid, high, now))
                priced += 1

        if (i + 1) % 20 == 0 or (i + 1) == len(groups_needed):
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(groups_needed) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1:>4}/{len(groups_needed)}] groups | "
                  f"{priced:,} prices saved | {rate:.1f} groups/sec | ETA: {eta:.0f}s")

        conn.commit()
        time.sleep(0.1)

    conn.commit()

    # Summary
    total_priced = conn.execute("SELECT COUNT(DISTINCT card_id) FROM prices WHERE source='tcgplayer'").fetchone()[0]
    total_entries = conn.execute("SELECT COUNT(*) FROM prices WHERE source='tcgplayer'").fetchone()[0]
    conn.close()

    elapsed = time.time() - start_time

    # Save timestamp
    ts_file = DB_PATH.parent / "last_refresh.txt"
    ts_file.write_text(str(time.time()))

    print(f"\n  ── DONE ──")
    print(f"  Time:              {elapsed:.1f}s")
    print(f"  Price entries:     {priced:,} (this run)")
    print(f"  Cards with prices: {total_priced:,}")
    print(f"  Total entries:     {total_entries:,}")
    print(f"  Errors:            {errors} groups failed")
    print(f"\n  Source: TCGPlayer via TCGCSV.com (updated daily ~20:00 UTC)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Fetch TCGPlayer prices via TCGCSV")
    parser.add_argument("--build-mapping", action="store_true",
                        help="Build card mapping (one-time)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild mapping + fetch prices")
    args = parser.parse_args()

    print()
    print("╔════════════════════════════════════════════════╗")
    print("║  TCGCSV Price Fetcher (TCGPlayer Market Prices) ║")
    print("║  Free · Daily · No API Key Required              ║")
    print("╚════════════════════════════════════════════════╝")

    if args.build_mapping or args.rebuild:
        mapping = build_mapping()
    elif MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            mapping = json.load(f)
        print(f"\n  Loaded existing mapping: {len(mapping):,} cards")
    else:
        print(f"\n  No mapping found. Building one first...")
        mapping = build_mapping()

    if not args.build_mapping:
        fetch_prices(mapping)


if __name__ == "__main__":
    main()