"""
PokéScanner — Download Japanese Cards from TCGPlayer via TCGCSV

TCGPlayer launched "Pokemon Japan" as a separate category in Oct 2024.
TCGCSV mirrors it with card images, names, numbers, and USD prices.

This script:
  1. Finds the Pokemon Japan category ID in TCGCSV
  2. Downloads all JP card product data (names, numbers, images)
  3. Saves images and adds to manifest
  4. Fetches TCGPlayer USD prices

Usage:
  py scripts/data/download_tcgcsv_jp.py              # Download everything
  py scripts/data/download_tcgcsv_jp.py --info-only  # Just show what's available
"""

import json
import re
import time
import asyncio
import argparse

_NON_CARD_PHRASES = [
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


def _is_product(name: str, card_number: str) -> bool:
    if card_number:
        return False
    if re.search(r'#[0-9a-zA-Z]', name):
        return False
    low = name.lower()
    if any(p in low for p in _NON_CARD_PHRASES):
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

import sqlite3
from pathlib import Path
from datetime import datetime

import aiohttp
import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CARD_IMAGES_DIR = PROJECT_ROOT / "data" / "card_images"
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
DB_PATH = PROJECT_ROOT / "data" / "prices" / "pokescanner.db"
MAPPING_PATH = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"

API_BASE = "https://tcgcsv.com/tcgplayer"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "PokéScanner/1.0"})

MAX_CONCURRENT = 10


def find_pokemon_japan_category():
    """Find the Pokemon Japan category ID from TCGCSV."""
    print("  Searching for Pokemon Japan category...")
    resp = SESSION.get(f"{API_BASE}/categories", timeout=30)
    resp.raise_for_status()
    data = resp.json()

    for cat in data.get("results", []):
        name = cat.get("name", "").lower()
        display = cat.get("displayName", "").lower()
        seo = cat.get("seoCategoryName", "").lower()

        if "pokemon" in name and "japan" in name:
            return cat["categoryId"], cat["name"]
        if "pokemon" in display and "japan" in display:
            return cat["categoryId"], cat["displayName"]
        if "pokemon" in seo and "japan" in seo:
            return cat["categoryId"], cat.get("name", seo)

    return None, None


def fetch_groups(category_id):
    """Fetch all groups (sets) for a category."""
    resp = SESSION.get(f"{API_BASE}/{category_id}/groups", timeout=30)
    resp.raise_for_status()
    return resp.json().get("results", [])


def fetch_products(category_id, group_id):
    """Fetch all products for a group."""
    resp = SESSION.get(f"{API_BASE}/{category_id}/{group_id}/products", timeout=30)
    resp.raise_for_status()
    return resp.json().get("results", [])


def fetch_prices(category_id, group_id):
    """Fetch all prices for a group."""
    resp = SESSION.get(f"{API_BASE}/{category_id}/{group_id}/prices", timeout=30)
    resp.raise_for_status()
    return resp.json().get("results", [])


async def download_image(session, url, dest, semaphore):
    """Download a single card image."""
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
    """Download a batch of images."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--info-only", action="store_true")
    args = parser.parse_args()

    print()
    print("╔════════════════════════════════════════════════════╗")
    print("║  TCGPlayer Japanese Cards Downloader (via TCGCSV)   ║")
    print("║  Images + USD Prices + Direct TCGPlayer URLs        ║")
    print("╚════════════════════════════════════════════════════╝")
    print()

    # Step 1: Find Pokemon Japan category
    cat_id, cat_name = find_pokemon_japan_category()
    if not cat_id:
        print("  ✗ Pokemon Japan category not found in TCGCSV!")
        print("  All Pokemon-related categories available:")
        try:
            resp = SESSION.get(f"{API_BASE}/categories", timeout=30)
            resp.raise_for_status()
            for c in resp.json().get("results", []):
                if "pokemon" in c.get("name", "").lower():
                    print(f"    {c['categoryId']:>4} | {c['name']}")
        except Exception:
            pass
        print("  Run: py scripts/data/download_all_en.py --list-categories  for the full list.")
        return

    print(f"  ✓ Found: {cat_name} (categoryId: {cat_id})")

    # Step 2: Fetch all JP sets
    print(f"  Fetching Japanese sets...")
    groups = fetch_groups(cat_id)
    print(f"  Japanese sets: {len(groups)}")

    if args.info_only:
        print(f"\n  Available Japanese sets:")
        for g in sorted(groups, key=lambda x: x.get("publishedOn", "")):
            print(f"    {g['groupId']:>6} | {g['name']}")
        print(f"\n  Total: {len(groups)} sets")
        return

    # Step 3: Load existing manifest
    manifest = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH) as f:
            manifest = json.load(f)
    print(f"  Existing manifest: {len(manifest):,} cards")

    # Load existing TCGCSV mapping
    mapping = {}
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            mapping = json.load(f)

    # Step 4: Process each set
    images_to_download = []
    new_cards = 0
    all_prices = []

    for i, group in enumerate(groups):
        group_id = group["groupId"]
        set_name = group["name"]

        try:
            products = fetch_products(cat_id, group_id)
        except Exception as e:
            print(f"  ⚠ Failed group {group_id}: {e}")
            continue

        # Also fetch prices
        try:
            prices = fetch_prices(cat_id, group_id)
            all_prices.extend([(group_id, p) for p in prices])
        except Exception:
            pass

        for product in products:
            pid = product["productId"]
            name = product_name(product)
            img_url = product.get("imageUrl", "")
            tcg_url = product.get("url", "")
            card_number = product_card_number(product)

            if not name or _is_product(name, card_number):
                continue

            # Create card ID
            card_id = f"jp-tcg-{group_id}-{pid}"

            # Image destination
            safe_set = set_name.replace(" ", "_").replace(":", "").replace("/", "-")[:50]
            img_dest = CARD_IMAGES_DIR / f"jp-{safe_set}" / f"{pid}.jpg"

            # Add to manifest
            manifest[card_id] = {
                "name": name,
                "set_id": f"jp-{group_id}",
                "set_name": f"[JP] {set_name}",
                "local_id": card_number.split("/")[0].strip() if card_number else str(pid),
                "series": "jp",
                "rarity": "",
                "category": "",
                "image_path": str(img_dest.relative_to(PROJECT_ROOT)),
                "image_base_url": img_url.replace("_200w.jpg", "") if img_url else "",
                "language": "ja",
            }

            # Add to TCGCSV mapping for direct URLs + prices
            mapping[card_id] = {
                "productId": pid,
                "url": tcg_url,
                "tcgplayer_name": name,
                "groupId": group_id,
                "categoryId": cat_id,
            }

            # Queue image download — use 400w for good CLIP matching
            if img_url:
                img_url = f"https://product-images.tcgplayer.com/fit-in/600x825/{pid}.jpg"
                # Force re-download if existing image is 200w (too small)
                force = False
                if img_dest.exists():
                    try:
                        from PIL import Image as _Img
                        with _Img.open(img_dest) as _im:
                            if _im.size[0] <= 200:
                                force = True
                    except Exception:
                        force = True
                if not img_dest.exists() or force:
                    images_to_download.append((img_url, img_dest))

            new_cards += 1

        if (i + 1) % 10 == 0 or (i + 1) == len(groups):
            print(f"  [{i+1}/{len(groups)}] sets | {new_cards:,} JP cards found")

        time.sleep(0.1)

    print(f"\n  New JP cards: {new_cards:,}")
    print(f"  Images to download: {len(images_to_download):,}")

    # Step 5: Download images
    if images_to_download:
        print(f"\n  Downloading {len(images_to_download):,} card images...")
        downloaded = asyncio.run(download_batch(images_to_download))
        print(f"  Downloaded: {downloaded:,}")

    # Step 6: Save manifest
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    # Step 7: Save updated TCGCSV mapping
    with open(MAPPING_PATH, "w") as f:
        json.dump(mapping, f, indent=2)

    # Step 8: Store prices in database
    if all_prices:
        print(f"\n  Storing {len(all_prices):,} price entries...")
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

        # Build product->card lookup
        pid_to_card = {v["productId"]: k for k, v in mapping.items() if k.startswith("jp-tcg-")}

        for group_id, price_entry in all_prices:
            pid = price_entry.get("productId")
            if pid not in pid_to_card:
                continue

            card_id = pid_to_card[pid]
            sub = price_entry.get("subTypeName", "Normal").lower()

            variant_map = {
                "normal": "normal", "holofoil": "holofoil",
                "reverse holofoil": "reverseHolofoil",
            }
            variant = variant_map.get(sub, sub)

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
                price_count += 1

        # Save TCGPlayer URLs
        for card_id, info in mapping.items():
            if card_id.startswith("jp-tcg-"):
                conn.execute("""
                    INSERT OR REPLACE INTO tcgplayer_links (card_id, product_id, url, tcgplayer_name)
                    VALUES (?, ?, ?, ?)
                """, (card_id, info["productId"], info.get("url", ""), info.get("tcgplayer_name", "")))

        conn.commit()
        conn.close()
        print(f"  Stored: {price_count:,} prices + {new_cards:,} TCGPlayer URLs")

    # Summary
    en_count  = sum(1 for k in manifest if k.startswith("en-tcg-"))
    ja_tcgdex = sum(1 for k in manifest if k.startswith("ja-"))
    ja_tcgcsv = sum(1 for k in manifest if k.startswith("jp-tcg-"))
    pc_count  = sum(1 for k in manifest if k.startswith("pc-"))
    other     = len(manifest) - en_count - ja_tcgdex - ja_tcgcsv - pc_count

    # Method C: JP PC-mapped cards still missing their image
    c_missing = 0
    try:
        import json as _json
        from pathlib import Path as _Path
        _pc_map_path = PROJECT_ROOT / "data" / "prices" / "pricecharting_mapping.json"
        _tcgcsv_path = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"
        if _pc_map_path.exists() and _tcgcsv_path.exists():
            with open(_pc_map_path) as f:
                _pc_map = _json.load(f)
            with open(_tcgcsv_path) as f:
                _tcgcsv = _json.load(f)
            _pid_to_cid = {str(v["productId"]): k for k, v in _tcgcsv.items()}
            for _pid in _pc_map:
                _cid = _pid_to_cid.get(_pid)
                if not _cid or not _cid.startswith("jp-tcg-"):
                    continue
                _info = manifest.get(_cid, {})
                _img  = _info.get("image_path", "")
                if not _img or not (PROJECT_ROOT / _img).exists():
                    c_missing += 1
    except Exception:
        pass

    print(f"\n  ═══ COMPLETE ═══")
    print(f"  English (TCGPlayer):      {en_count:>7,}")
    print(f"  Japanese (TCGdex):        {ja_tcgdex:>7,}")
    print(f"  Japanese (TCGPlayer):     {ja_tcgcsv:>7,}")
    print(f"  PC Extras (Method B):     {pc_count:>7,}")
    print(f"  Other:                    {other:>7,}")
    print(f"  Total manifest:           {len(manifest):>7,}")
    if c_missing:
        print(f"\n  ⚠ Method C: {c_missing:,} JP PC-mapped cards still missing images")
        print(f"    Run: py scripts/data/download_pricecharting_extras.py --method-c")
    print(f"\n  Next steps:")
    print(f"    py scripts/data/build_db.py --rebuild")
    print(f"    py scripts/index/build_embeddings.py")


if __name__ == "__main__":
    main()