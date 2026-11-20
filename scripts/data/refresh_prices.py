"""
PokéScanner — Price Fetcher

Fetches market prices from TCGdex API (free, no key required) and
stores them in the local SQLite database.

Pricing sources:
  - TCGPlayer (USD): market, low, mid, high prices
  - Cardmarket (EUR): trend, avg, low prices

Usage:
  py scripts/data/refresh_prices.py            # Fetch all prices
  py scripts/data/refresh_prices.py --set me03 # Fetch one set only
  py scripts/data/refresh_prices.py --workers 5 # Parallel workers (default 8)
"""

import json
import sqlite3
import time
import argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
DB_PATH = PROJECT_ROOT / "data" / "prices" / "pokescanner.db"

API_BASE = "https://api.tcgdex.net/v2/en"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "PokéScanner/1.0"})


def fetch_card_price(card_id: str, set_id: str, local_id: str) -> dict:
    """Fetch pricing for a single card from TCGdex."""
    url = f"{API_BASE}/cards/{set_id}-{local_id}"
    try:
        resp = SESSION.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            return {"card_id": card_id, "pricing": data.get("pricing", {})}
        elif resp.status_code == 404:
            return {"card_id": card_id, "pricing": {}}
        else:
            return {"card_id": card_id, "pricing": {}, "error": resp.status_code}
    except Exception as e:
        return {"card_id": card_id, "pricing": {}, "error": str(e)}


def store_prices(conn: sqlite3.Connection, card_id: str, pricing: dict):
    """Store pricing data for a card in the database."""
    if not pricing:
        return 0

    count = 0
    now = datetime.utcnow().isoformat()

    # TCGPlayer prices (USD)
    tcgp = pricing.get("tcgplayer", {})
    if tcgp:
        updated = tcgp.get("updated", now)

        for variant_key in ["normal", "reverse", "holo", "1stEdition"]:
            variant_data = tcgp.get(variant_key)
            if not variant_data or not isinstance(variant_data, dict):
                continue

            # Map variant names to our database format
            variant_map = {
                "normal": "normal",
                "reverse": "reverseHolofoil",
                "holo": "holofoil",
                "1stEdition": "1stEditionHolofoil",
            }
            variant_name = variant_map.get(variant_key, variant_key)

            conn.execute("""
                INSERT OR REPLACE INTO prices
                (card_id, variant, source, market_price, low_price, mid_price, high_price, trend_price, last_updated)
                VALUES (?, ?, 'tcgplayer', ?, ?, ?, ?, NULL, ?)
            """, (
                card_id,
                variant_name,
                variant_data.get("marketPrice"),
                variant_data.get("lowPrice"),
                variant_data.get("midPrice"),
                variant_data.get("highPrice"),
                updated,
            ))
            count += 1

    # Cardmarket prices (EUR)
    cm = pricing.get("cardmarket", {})
    if cm:
        updated = cm.get("updated", now)

        # Standard variant
        if cm.get("avg") is not None or cm.get("low") is not None:
            conn.execute("""
                INSERT OR REPLACE INTO prices
                (card_id, variant, source, market_price, low_price, mid_price, high_price, trend_price, last_updated)
                VALUES (?, 'normal', 'cardmarket', ?, ?, ?, NULL, ?, ?)
            """, (
                card_id,
                cm.get("avg"),
                cm.get("low"),
                cm.get("avg30"),
                cm.get("trend"),
                updated,
            ))
            count += 1

        # Holo variant
        if cm.get("avg-holo") is not None:
            conn.execute("""
                INSERT OR REPLACE INTO prices
                (card_id, variant, source, market_price, low_price, mid_price, high_price, trend_price, last_updated)
                VALUES (?, 'holofoil', 'cardmarket', ?, ?, ?, NULL, ?, ?)
            """, (
                card_id,
                cm.get("avg-holo"),
                cm.get("low-holo"),
                cm.get("avg30-holo"),
                cm.get("trend-holo"),
                updated,
            ))
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description="Fetch card prices from TCGdex")
    parser.add_argument("--set", type=str, help="Fetch prices for a specific set only")
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers (default 8)")
    parser.add_argument("--limit", type=int, default=0, help="Limit total cards (for testing)")
    args = parser.parse_args()

    print()
    print("╔════════════════════════════════════════════╗")
    print("║  PokéScanner — Price Fetcher                ║")
    print("║  Source: TCGdex (TCGPlayer + Cardmarket)     ║")
    print("╚════════════════════════════════════════════╝")
    print()

    # Load manifest
    if not MANIFEST_PATH.exists():
        print(f"  ✗ Manifest not found: {MANIFEST_PATH}")
        return

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    print(f"  Cards in manifest: {len(manifest):,}")

    # Filter by set if requested
    cards = list(manifest.items())
    
    # Skip cards already priced by TCGCSV
    tcgcsv_mapping = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"
    if tcgcsv_mapping.exists():
        import json as _json
        with open(tcgcsv_mapping) as f:
            mapped = set(_json.load(f).keys())
        before = len(cards)
        cards = [(cid, info) for cid, info in cards if cid not in mapped]
        print(f"  Skipping {before - len(cards):,} TCGCSV-mapped cards")

    if args.set:
        cards = [(cid, info) for cid, info in cards if info.get("set_id") == args.set]
        print(f"  Filtered to set '{args.set}': {len(cards)} cards")

    if args.limit:
        cards = cards[:args.limit]
        print(f"  Limited to: {len(cards)} cards")

    if not cards:
        print("  No cards to process.")
        return

    # Connect to database
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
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
    conn.commit()

    # Count existing prices
    existing = conn.execute("SELECT COUNT(DISTINCT card_id) FROM prices").fetchone()[0]
    print(f"  Existing prices: {existing:,} cards")
    print(f"  Workers: {args.workers}")
    print()

    # Fetch prices in parallel
    total = len(cards)
    fetched = 0
    priced = 0
    errors = 0
    start_time = time.time()

    print(f"  Fetching prices for {total:,} cards...")
    print()

    def fetch_one(item):
        card_id, info = item
        set_id = info.get("set_id", "")
        local_id = info.get("local_id", "")
        return fetch_card_price(card_id, set_id, local_id)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(fetch_one, item): item for item in cards}

        for future in as_completed(futures):
            result = future.result()
            fetched += 1

            if "error" in result:
                errors += 1
            elif result["pricing"]:
                n = store_prices(conn, result["card_id"], result["pricing"])
                if n > 0:
                    priced += 1

            # Progress every 100 cards
            if fetched % 100 == 0 or fetched == total:
                elapsed = time.time() - start_time
                rate = fetched / elapsed if elapsed > 0 else 0
                eta = (total - fetched) / rate if rate > 0 else 0
                print(f"  [{fetched:>6,}/{total:,}] "
                      f"priced: {priced:,} | errors: {errors} | "
                      f"{rate:.1f} cards/sec | ETA: {eta:.0f}s")

                # Commit periodically
                conn.commit()

    # Final commit
    conn.commit()

    # Summary
    elapsed = time.time() - start_time
    total_priced = conn.execute("SELECT COUNT(DISTINCT card_id) FROM prices").fetchone()[0]
    total_entries = conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]

    conn.close()

    # Save refresh timestamp
    ts_file = DB_PATH.parent / "last_refresh.txt"
    ts_file.write_text(str(time.time()))

    print()
    print(f"  ═══ DONE ═══")
    print(f"  Time:           {elapsed:.1f}s")
    print(f"  Cards fetched:  {fetched:,}")
    print(f"  Cards w/ price: {priced:,} (this run)")
    print(f"  Total in DB:    {total_priced:,} cards, {total_entries:,} price entries")
    print(f"  Errors:         {errors}")
    print()
    print(f"  Prices saved to: {DB_PATH}")
    print(f"  Run this daily to keep prices fresh.")


if __name__ == "__main__":
    main()