"""
PokéScanner — Download ALL English Cards from TCGPlayer via TCGCSV

Replaces the old TCGdex system entirely. Downloads every English
Pokemon card from TCGPlayer with 600x825 images, USD prices,
and direct product URLs.

Usage:
  py scripts/data/download_all_en.py              # Download everything
  py scripts/data/download_all_en.py --info-only  # Just show what's available
"""

import json
import re
import time
import asyncio
import argparse
import sqlite3
from pathlib import Path
from datetime import datetime

import aiohttp
import requests
from tqdm import tqdm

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


def is_product(name: str, card_number: str) -> bool:
    """Return True if this entry is a retail product, not an individual card."""
    if card_number:
        return False  # card number guarantees it's a real card
    if re.search(r'#[0-9a-zA-Z]', name):
        return False
    low = name.lower()
    if any(p in low for p in NON_CARD_PHRASES):
        return True
    if re.search(r'\bbox\b', low) and "box topper" not in low:
        return True
    if re.search(r'\btins?\b', low):
        return True
    return False


def product_name(product: dict) -> str:
    """TCGCSV sometimes sends "cleanName": null, so .get() defaults don't apply."""
    return product.get("cleanName") or product.get("name") or ""


def product_card_number(product: dict) -> str:
    for ext in product.get("extendedData", []):
        if ext.get("name") == "Number":
            return ext.get("value") or ""
    return ""

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CARD_IMAGES_DIR = PROJECT_ROOT / "data" / "card_images"
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
DB_PATH = PROJECT_ROOT / "data" / "prices" / "pokescanner.db"
MAPPING_PATH = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"

API_BASE = "https://tcgcsv.com/tcgplayer"
EN_CATEGORY = 3
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "PokéScanner/1.0"})

MAX_CONCURRENT = 10


async def download_image(session, url, dest, semaphore):
    async with semaphore:
        for attempt in range(3):
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        data = await resp.read()
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                        return True
                    elif resp.status == 404:
                        return False
            except Exception:
                if attempt < 2:
                    await asyncio.sleep(1)
    return False


async def download_batch(items):
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    async with aiohttp.ClientSession() as session:
        tasks = [download_image(session, url, dest, semaphore) for url, dest in items]
        results = []
        with tqdm(total=len(tasks), desc="  Downloading", unit="img") as pbar:
            for coro in asyncio.as_completed(tasks):
                result = await coro
                results.append(result)
                pbar.update(1)
        return sum(1 for r in results if r)


def list_all_categories():
    """Print all TCGCSV categories so the user can find Topps, sealed, etc."""
    resp = SESSION.get(f"{API_BASE}/categories", timeout=30)
    resp.raise_for_status()
    cats = resp.json().get("results", [])
    print(f"\n  All TCGCSV categories ({len(cats)} total):")
    for c in sorted(cats, key=lambda x: x.get("name", "")):
        print(f"    {c['categoryId']:>4} | {c['name']}")
    print(f"\n  Pass extra category IDs with --extra-categories, e.g.:")
    print(f"    py scripts/data/download_all_en.py --extra-categories 22,57")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--info-only", action="store_true")
    parser.add_argument("--list-categories", action="store_true",
                        help="List all TCGCSV category IDs and exit")
    parser.add_argument("--extra-categories", type=str, default="",
                        help="Comma-separated extra category IDs to also download "
                             "(e.g. Topps Pokemon category). Use --list-categories to find IDs.")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  Download ALL English Cards (TCGPlayer via TCGCSV)    ║")
    print("║  600x825 Images + USD Prices + Direct URLs            ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    if args.list_categories:
        list_all_categories()
        return

    # Build list of categories to download: always includes EN_CATEGORY (3)
    extra_ids = [int(x.strip()) for x in args.extra_categories.split(",") if x.strip().isdigit()]
    category_ids = [EN_CATEGORY] + extra_ids
    if extra_ids:
        print(f"  Categories: {category_ids} (EN + extras)")

    # Fetch groups from all requested categories
    all_groups = []  # list of (category_id, group_dict)
    for cat_id in category_ids:
        print(f"  Fetching groups for category {cat_id}...")
        resp = SESSION.get(f"{API_BASE}/{cat_id}/groups", timeout=30)
        resp.raise_for_status()
        groups = resp.json().get("results", [])
        all_groups.extend((cat_id, g) for g in groups)
        print(f"    {len(groups)} groups")

    if args.info_only:
        for cat_id, g in all_groups:
            print(f"    [{cat_id}] {g['groupId']:>6} | {g['name']}")
        print(f"\n  Total: {len(all_groups)} groups")
        return

    # Load existing manifest (keep JP cards, replace EN)
    manifest = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH) as f:
            old = json.load(f)
        # Keep all non-EN cards (JP from download_jp_cards, promos, any manual adds)
        for k, v in old.items():
            if not k.startswith("en-tcg-"):
                manifest[k] = v
        print(f"  Kept {len(manifest):,} non-EN cards from existing manifest")

    # Load existing mapping (keep JP and any non-EN-category entries)
    mapping = {}
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            old_map = json.load(f)
        for k, v in old_map.items():
            if v.get("categoryId") not in category_ids:
                mapping[k] = v
        print(f"  Kept {len(mapping):,} non-EN mapping entries")

    # Process all groups across all requested categories
    images_to_download = []
    all_prices = []
    card_count = 0

    for i, (cat_id, group) in enumerate(all_groups):
        group_id = group["groupId"]
        set_name = group["name"]

        try:
            resp = SESSION.get(f"{API_BASE}/{cat_id}/{group_id}/products", timeout=30)
            resp.raise_for_status()
            products = resp.json().get("results", [])
        except Exception as e:
            print(f"  ⚠ Failed group {group_id}: {e}")
            continue

        try:
            resp = SESSION.get(f"{API_BASE}/{cat_id}/{group_id}/prices", timeout=30)
            resp.raise_for_status()
            prices = resp.json().get("results", [])
            all_prices.extend([(cat_id, group_id, p) for p in prices])
        except Exception:
            pass

        for product in products:
            pid = product["productId"]
            name = product_name(product)
            img_url = product.get("imageUrl", "")
            tcg_url = product.get("url", "")
            card_number = product_card_number(product)

            if not name or is_product(name, card_number):
                continue

            card_id = f"en-tcg-{group_id}-{pid}"

            safe_set = set_name.replace(" ", "_").replace(":", "").replace("/", "-")[:50]
            img_dest = CARD_IMAGES_DIR / f"en-{safe_set}" / f"{pid}.jpg"

            manifest[card_id] = {
                "name": name,
                "set_id": f"en-{group_id}",
                "set_name": set_name,
                "local_id": card_number.split("/")[0].strip() if card_number else str(pid),
                "series": "en",
                "rarity": "",
                "category": "",
                "image_path": str(img_dest.relative_to(PROJECT_ROOT)),
                "image_base_url": "",
                "language": "en",
            }

            mapping[card_id] = {
                "productId": pid,
                "url": tcg_url,
                "tcgplayer_name": name,
                "groupId": group_id,
                "categoryId": cat_id,
            }

            img_url = f"https://product-images.tcgplayer.com/fit-in/600x825/{pid}.jpg"
            if not img_dest.exists():
                images_to_download.append((img_url, img_dest))

            card_count += 1

        if (i + 1) % 20 == 0 or (i + 1) == len(all_groups):
            print(f"  [{i+1}/{len(all_groups)}] groups | {card_count:,} cards found")

        time.sleep(0.1)

    print(f"\n  EN single cards: {card_count:,}")
    print(f"  Images to download: {len(images_to_download):,}")

    # Download images
    if images_to_download:
        print(f"\n  Downloading {len(images_to_download):,} card images...")
        downloaded = asyncio.run(download_batch(images_to_download))
        print(f"  Downloaded: {downloaded:,}")

    # Save manifest
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    # Save mapping
    with open(MAPPING_PATH, "w") as f:
        json.dump(mapping, f, indent=2)

    # Store prices + URLs
    if all_prices:
        print(f"\n  Storing prices...")
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prices (
                card_id TEXT NOT NULL, variant TEXT NOT NULL DEFAULT 'normal',
                source TEXT NOT NULL DEFAULT 'tcgplayer', market_price REAL,
                low_price REAL, mid_price REAL, high_price REAL,
                trend_price REAL, last_updated TEXT,
                PRIMARY KEY (card_id, variant, source))
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tcgplayer_links (
                card_id TEXT PRIMARY KEY, product_id INTEGER,
                url TEXT, tcgplayer_name TEXT)
        """)

        now = datetime.utcnow().isoformat()
        price_count = 0

        pid_to_card = {}
        for cid, info in mapping.items():
            if cid.startswith("en-tcg-"):
                pid_to_card[info["productId"]] = cid

        for _, _, pe in all_prices:
            pid = pe.get("productId")
            if pid not in pid_to_card:
                continue

            card_id = pid_to_card[pid]
            sub = pe.get("subTypeName", "Normal").lower()
            variant_map = {
                "normal": "normal", "holofoil": "holofoil",
                "reverse holofoil": "reverseHolofoil",
                "1st edition holofoil": "1stEditionHolofoil",
                "1st edition normal": "1stEditionNormal",
                "unlimited holofoil": "holofoil",
                "unlimited normal": "normal",
            }
            variant = variant_map.get(sub, sub)

            market = pe.get("marketPrice")
            low = pe.get("lowPrice")
            mid = pe.get("midPrice")
            high = pe.get("highPrice")

            if market or low or mid or high:
                conn.execute("""
                    INSERT OR REPLACE INTO prices
                    (card_id, variant, source, market_price, low_price, mid_price, high_price, trend_price, last_updated)
                    VALUES (?, ?, 'tcgplayer', ?, ?, ?, ?, NULL, ?)
                """, (card_id, variant, market, low, mid, high, now))
                price_count += 1

        for cid, info in mapping.items():
            if cid.startswith("en-tcg-"):
                conn.execute("""
                    INSERT OR REPLACE INTO tcgplayer_links (card_id, product_id, url, tcgplayer_name)
                    VALUES (?, ?, ?, ?)
                """, (cid, info["productId"], info.get("url", ""), info.get("tcgplayer_name", "")))

        conn.commit()
        conn.close()
        print(f"  Stored: {price_count:,} prices")

    en_count = sum(1 for k in manifest if k.startswith("en-tcg-"))
    jp_count = sum(1 for k in manifest if k.startswith("jp-tcg-"))
    pc_count = sum(1 for k in manifest if k.startswith("pc-"))
    other    = len(manifest) - en_count - jp_count - pc_count

    # Method C: PC-mapped cards still missing their image after this run
    c_missing = 0
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            _tcgcsv = json.load(f)
        _pid_to_cid = {str(v["productId"]): k for k, v in _tcgcsv.items()}
        try:
            import json as _json
            from pathlib import Path as _Path
            _pc_map_path = PROJECT_ROOT / "data" / "prices" / "pricecharting_mapping.json"
            if _pc_map_path.exists():
                with open(_pc_map_path) as f:
                    _pc_map = _json.load(f)
                for _pid in _pc_map:
                    _cid = _pid_to_cid.get(_pid)
                    if not _cid:
                        continue
                    _info = manifest.get(_cid, {})
                    _img  = _info.get("image_path", "")
                    if not _img or not (PROJECT_ROOT / _img).exists():
                        c_missing += 1
        except Exception:
            pass

    print(f"\n  ═══ COMPLETE ═══")
    print(f"  English (TCGPlayer):        {en_count:>7,}")
    print(f"  Japanese (TCGPlayer):       {jp_count:>7,}")
    print(f"  PC Extras (Method B):       {pc_count:>7,}")
    print(f"  Other (promos/etc.):        {other:>7,}")
    print(f"  Total manifest:             {len(manifest):>7,}")
    if c_missing:
        print(f"\n  ⚠ Method C: {c_missing:,} PC-mapped cards still missing images")
        print(f"    Run: py scripts/data/download_pricecharting_extras.py --method-c")
    print(f"\n  Next steps:")
    print(f"    py scripts/data/build_db.py --rebuild")
    print(f"    py scripts/index/build_embeddings.py")
    print(f"\n  Old TCGdex folders can be deleted:")
    print(f"    Remove-Item -Recurse -Force data\\card_images\\base1, data\\card_images\\sv*, etc.")


if __name__ == "__main__":
    main()
