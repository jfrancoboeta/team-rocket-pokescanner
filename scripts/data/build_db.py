"""
PokéScanner — Phase 1.3 & 1.4: Build Local SQLite Database

Reads the card manifest and detailed card data produced by download_cards.py
and builds a fast local SQLite database for sub-millisecond price lookups.

Usage:
  python scripts/data/build_db.py
  python scripts/data/build_db.py --rebuild   # Drop and recreate all tables
"""

import json
import sqlite3
import argparse
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
DETAILED_PATH = PROJECT_ROOT / "data" / "cards_detailed.json"
DB_PATH = PROJECT_ROOT / "data" / "prices" / "pokescanner.db"


def create_tables(conn: sqlite3.Connection):
    """Create the database schema."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS cards (
            card_id         TEXT PRIMARY KEY,
            name            TEXT NOT NULL,
            set_id          TEXT NOT NULL,
            set_name        TEXT,
            local_id        TEXT,
            series          TEXT,
            hp              INTEGER,
            types           TEXT,  -- JSON array
            rarity          TEXT,
            category        TEXT,  -- Pokemon, Trainer, Energy
            stage           TEXT,  -- Basic, Stage1, Stage2, etc.
            artist          TEXT,
            image_path      TEXT,
            image_base_url  TEXT
        );

        CREATE TABLE IF NOT EXISTS prices (
            card_id         TEXT NOT NULL,
            variant         TEXT NOT NULL DEFAULT 'normal',
            source          TEXT NOT NULL DEFAULT 'tcgplayer', -- tcgplayer, cardmarket
            market_price    REAL,
            low_price       REAL,
            mid_price       REAL,
            high_price      REAL,
            trend_price     REAL,
            last_updated    TEXT,
            PRIMARY KEY (card_id, variant, source),
            FOREIGN KEY (card_id) REFERENCES cards(card_id)
        );

        CREATE TABLE IF NOT EXISTS sets (
            set_id          TEXT PRIMARY KEY,
            name            TEXT,
            series          TEXT,
            release_date    TEXT,
            card_count      INTEGER
        );

        -- Indexes for fast lookup
        CREATE INDEX IF NOT EXISTS idx_cards_name ON cards(name);
        CREATE INDEX IF NOT EXISTS idx_cards_set ON cards(set_id);
        CREATE INDEX IF NOT EXISTS idx_cards_rarity ON cards(rarity);
        CREATE INDEX IF NOT EXISTS idx_prices_card ON prices(card_id);
    """)
    conn.commit()


def populate_from_manifest(conn: sqlite3.Connection, manifest: dict):
    """Insert basic card data from the download manifest."""
    cursor = conn.cursor()
    count = 0

    for card_id, info in manifest.items():
        cursor.execute("""
            INSERT OR REPLACE INTO cards
            (card_id, name, set_id, set_name, local_id, series, image_path, image_base_url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            card_id,
            info.get("name") or "Unknown",
            info.get("set_id", ""),
            info.get("set_name", ""),
            info.get("local_id", ""),
            info.get("series", ""),
            info.get("image_local_path", ""),
            info.get("image_base_url", ""),
        ))
        count += 1

    conn.commit()
    print(f"  ✓ Inserted {count} cards from manifest")


def populate_from_detailed(conn: sqlite3.Connection, detailed: dict):
    """Insert detailed card data and pricing."""
    cursor = conn.cursor()
    card_count = 0
    price_count = 0

    for card_id, info in detailed.items():
        # Update card with detailed fields
        cursor.execute("""
            UPDATE cards SET
                hp = ?, types = ?, rarity = ?, category = ?,
                stage = ?, artist = ?
            WHERE card_id = ?
        """, (
            info.get("hp"),
            json.dumps(info.get("types", [])),
            info.get("rarity", ""),
            info.get("category", ""),
            info.get("stage", ""),
            info.get("artist", ""),
            card_id,
        ))
        card_count += 1

        # Insert TCGPlayer prices
        tcg = info.get("tcgplayer", {})
        if isinstance(tcg, dict):
            prices = tcg.get("prices", tcg)
            if isinstance(prices, dict):
                for variant, price_data in prices.items():
                    if isinstance(price_data, dict):
                        cursor.execute("""
                            INSERT OR REPLACE INTO prices
                            (card_id, variant, source, market_price, low_price,
                             mid_price, high_price, last_updated)
                            VALUES (?, ?, 'tcgplayer', ?, ?, ?, ?, ?)
                        """, (
                            card_id,
                            variant,
                            price_data.get("market") or price_data.get("averageSellPrice"),
                            price_data.get("low") or price_data.get("lowPrice"),
                            price_data.get("mid"),
                            price_data.get("high"),
                            datetime.now().isoformat(),
                        ))
                        price_count += 1

        # Insert Cardmarket prices
        cm = info.get("cardmarket", {})
        if isinstance(cm, dict):
            prices = cm.get("prices", cm)
            if isinstance(prices, dict):
                cursor.execute("""
                    INSERT OR REPLACE INTO prices
                    (card_id, variant, source, market_price, low_price,
                     trend_price, last_updated)
                    VALUES (?, 'normal', 'cardmarket', ?, ?, ?, ?)
                """, (
                    card_id,
                    prices.get("averageSellPrice"),
                    prices.get("lowPrice"),
                    prices.get("trendPrice"),
                    datetime.now().isoformat(),
                ))
                price_count += 1

    conn.commit()
    print(f"  ✓ Updated {card_count} cards with detailed data")
    print(f"  ✓ Inserted {price_count} price records")


def print_stats(conn: sqlite3.Connection):
    """Print database statistics."""
    cursor = conn.cursor()

    total_cards = cursor.execute("SELECT COUNT(*) FROM cards").fetchone()[0]
    total_prices = cursor.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
    cards_with_prices = cursor.execute(
        "SELECT COUNT(DISTINCT card_id) FROM prices WHERE market_price IS NOT NULL"
    ).fetchone()[0]
    unique_sets = cursor.execute("SELECT COUNT(DISTINCT set_id) FROM cards").fetchone()[0]

    # Price range
    min_price = cursor.execute(
        "SELECT MIN(market_price) FROM prices WHERE market_price > 0"
    ).fetchone()[0]
    max_price = cursor.execute(
        "SELECT MAX(market_price) FROM prices"
    ).fetchone()[0]

    # Most expensive card
    top_card = cursor.execute("""
        SELECT c.name, c.set_name, p.variant, p.market_price
        FROM prices p JOIN cards c ON p.card_id = c.card_id
        WHERE p.market_price IS NOT NULL
        ORDER BY p.market_price DESC LIMIT 1
    """).fetchone()

    print()
    print("  ── Database Stats ──")
    print(f"  Total cards:        {total_cards:,}")
    print(f"  Total price records: {total_prices:,}")
    print(f"  Cards with pricing:  {cards_with_prices:,}")
    print(f"  Unique sets:         {unique_sets}")
    if min_price and max_price:
        print(f"  Price range:         ${min_price:.2f} — ${max_price:,.2f}")
    if top_card:
        print(f"  Most expensive:      {top_card[0]} ({top_card[1]}) "
              f"[{top_card[2]}] — ${top_card[3]:,.2f}")
    print()


def main():
    parser = argparse.ArgumentParser(description="PokéScanner — Build SQLite Database")
    parser.add_argument("--rebuild", action="store_true", help="Drop and recreate all tables")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════╗")
    print("║  PokéScanner — Database Builder              ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    # Ensure directory exists
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    if args.rebuild and DB_PATH.exists():
        DB_PATH.unlink()
        print("  Dropped existing database")

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")  # Better concurrent read performance
    conn.execute("PRAGMA cache_size=-64000")  # 64MB cache
    create_tables(conn)

    # Load manifest
    if MANIFEST_PATH.exists():
        print(f"  Loading manifest from {MANIFEST_PATH}...")
        with open(MANIFEST_PATH, "r") as f:
            manifest = json.load(f)
        populate_from_manifest(conn, manifest)
    else:
        print(f"  ⚠ No manifest found at {MANIFEST_PATH}")
        print(f"    Run: python scripts/data/download_all_en.py first")

    # Load detailed data with pricing
    if DETAILED_PATH.exists():
        print(f"  Loading detailed data from {DETAILED_PATH}...")
        with open(DETAILED_PATH, "r") as f:
            detailed = json.load(f)
        populate_from_detailed(conn, detailed)
    else:
        print(f"  ⚠ No detailed data found at {DETAILED_PATH}")
        print(f"    Run: python scripts/data/fetch_tcgcsv_prices.py for pricing (cards_detailed.json is legacy/optional)")

    print_stats(conn)

    # Quick lookup test
    cursor = conn.cursor()
    test = cursor.execute(
        "SELECT card_id, name, set_name FROM cards LIMIT 5"
    ).fetchall()
    if test:
        print("  ── Sample records ──")
        for row in test:
            print(f"    {row[0]}: {row[1]} ({row[2]})")
    print()

    conn.close()
    print(f"  ✓ Database saved to {DB_PATH}")
    print(f"    Size: {DB_PATH.stat().st_size / 1024 / 1024:.1f} MB")
    print()
    print("  Next: py scripts/index/build_embeddings.py")


if __name__ == "__main__":
    main()
