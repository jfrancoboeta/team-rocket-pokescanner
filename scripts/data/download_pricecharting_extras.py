"""
PokéScanner — Download Extra Cards from PriceCharting

Fills dataset gaps not covered by the main TCGPlayer downloads.

  Method B: unmapped_pricecharting.json — cards with no TCGPlayer match
            (rare promos, Old Maid, Japanese exclusives, Topps, Korean, etc.)
            Products are filtered out at download time using name matching.
            → scrapes PC page for GCS image hash
            → downloads 1600px image, resizes to 600×825 with PIL
            → manifest key: pc-{pc_id}

  Method C: pricecharting_mapping.json — TCGPlayer cards that have a PC
            mapping but are missing their image on disk
            → re-downloads from TCGPlayer at fit-in/600x825

Images are resized with PIL only — no YOLO crop correction applied.
PriceCharting images are already centered card scans.

Usage:
  py scripts/data/download_pricecharting_extras.py             # Both methods
  py scripts/data/download_pricecharting_extras.py --method-b  # Method B only
  py scripts/data/download_pricecharting_extras.py --method-c  # Method C only
  py scripts/data/download_pricecharting_extras.py --dry-run   # Count only, no downloads
"""

import sys
import json
import re
import asyncio
import argparse
from io import BytesIO
from pathlib import Path

import aiohttp
from tqdm import tqdm
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT    = Path(__file__).resolve().parents[2]
CARD_IMAGES_DIR = PROJECT_ROOT / "data" / "card_images"
MANIFEST_PATH   = PROJECT_ROOT / "data" / "card_manifest.json"
UNMAPPED_PATH   = PROJECT_ROOT / "data" / "prices" / "unmapped_pricecharting.json"
PC_MAPPING_PATH = PROJECT_ROOT / "data" / "prices" / "pricecharting_mapping.json"
TCGCSV_MAP_PATH = PROJECT_ROOT / "data" / "prices" / "tcgcsv_mapping.json"
PC_BLOCKLIST_PATH = PROJECT_ROOT / "data" / "prices" / "pc_blocklist.json"


def _load_pc_blocklist() -> set:
    if PC_BLOCKLIST_PATH.exists():
        with open(PC_BLOCKLIST_PATH) as f:
            return {int(e["pc_id"]) for e in json.load(f)}
    return set()

TARGET_W, TARGET_H = 600, 825
PC_GCS_BASE    = "https://storage.googleapis.com/images.pricecharting.com"
PC_IMG_RE      = re.compile(
    r'storage\.googleapis\.com/images\.pricecharting\.com/([^\s"\'/]+)/\d+\.jpg'
)
PC_CONCURRENT  = 3    # polite rate to PriceCharting
TCG_CONCURRENT = 10

# ── Product filter ────────────────────────────────────────────────────────────
# Phrases that only appear in product names, never in individual card names.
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
]


def is_product(name: str) -> bool:
    """
    Return True if the entry is a retail product, not an individual card.

    Cards are kept if:
    - They have a card number (#N) — products never have card numbers.
    Otherwise, checked against known product phrases and "* Box" pattern.
    """
    # Card numbers guarantee it's a real card regardless of any other keywords
    if re.search(r'#[0-9a-zA-Z]', name):
        return False

    low = name.lower()
    if any(p in low for p in NON_CARD_PHRASES):
        return True

    # Generic "Box" suffix (but not "Box Topper" which is a real card variant)
    if re.search(r'\bbox\b', low) and "box topper" not in low:
        return True

    return False


# ── Image helpers ─────────────────────────────────────────────────────────────

def resize_to_target(data: bytes) -> bytes:
    """Resize raw image bytes to TARGET_W × TARGET_H using LANCZOS."""
    img = Image.open(BytesIO(data)).convert("RGB")
    img = img.resize((TARGET_W, TARGET_H), Image.LANCZOS)
    out = BytesIO()
    img.save(out, format="JPEG", quality=92)
    return out.getvalue()


# ── Method B ──────────────────────────────────────────────────────────────────

async def fetch_pc_image_hash(session: aiohttp.ClientSession, url: str,
                               semaphore: asyncio.Semaphore) -> str | None:
    """Scrape a PriceCharting page and return the GCS image hash."""
    async with semaphore:
        for attempt in range(3):
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                    if resp.status == 200:
                        text = await resp.text()
                        m = PC_IMG_RE.search(text)
                        return m.group(1) if m else None
                    if resp.status == 404:
                        return None
            except Exception:
                if attempt < 2:
                    await asyncio.sleep(2)
    return None


async def download_and_resize(session: aiohttp.ClientSession, hash_: str,
                               dest: Path, semaphore: asyncio.Semaphore) -> bool:
    """Download PC 1600px image, resize to 600×825, save."""
    for size in ("1600", "240"):
        url = f"{PC_GCS_BASE}/{hash_}/{size}.jpg"
        async with semaphore:
            for attempt in range(3):
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                        if resp.status == 200:
                            raw = await resp.read()
                            resized = resize_to_target(raw)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(resized)
                            return True
                        if resp.status == 404:
                            break
                except Exception:
                    if attempt < 2:
                        await asyncio.sleep(1)
    return False


async def run_method_b(entries: list[dict], manifest: dict, dry_run: bool) -> int:
    """Filter products, scrape PC pages, download + resize images."""
    semaphore = asyncio.Semaphore(PC_CONCURRENT)
    headers = {"User-Agent": "PokéScanner/1.0"}
    blocklist = _load_pc_blocklist()

    to_process = []
    skipped_product  = 0
    skipped_blocklist = 0
    skipped_exists   = 0

    for entry in entries:
        pc_id    = entry["pc_id"]
        name     = entry.get("name", "")
        url      = entry.get("url", "")
        set_slug = entry.get("set_slug", "unknown")

        if not url:
            continue

        if int(pc_id) in blocklist:
            skipped_blocklist += 1
            continue

        # Filter products before touching the network
        if is_product(name):
            skipped_product += 1
            continue

        card_id  = f"pc-{pc_id}"
        safe_slug = set_slug.replace(" ", "_").replace(":", "").replace("/", "-")[:50]
        img_dest  = CARD_IMAGES_DIR / f"pc-{safe_slug}" / f"{pc_id}.jpg"

        if img_dest.exists():
            skipped_exists += 1
            if card_id not in manifest:
                card_num = entry.get("card_num", "")
                manifest[card_id] = _make_manifest_entry(
                    name, set_slug, pc_id, card_num, img_dest, url)
            continue

        to_process.append((entry, card_id, img_dest, url))

    print(f"    Skipped (blocklist)      : {skipped_blocklist:,}")
    print(f"    Skipped (product filter) : {skipped_product:,}")
    print(f"    Skipped (already on disk): {skipped_exists:,}")
    print(f"    To scrape + download     : {len(to_process):,}")

    if dry_run or not to_process:
        return 0

    downloaded = 0
    async with aiohttp.ClientSession(headers=headers) as session:
        with tqdm(total=len(to_process), desc="  [B] Downloading", unit="card") as pbar:
            for entry, card_id, img_dest, page_url in to_process:
                pc_id    = entry["pc_id"]
                name     = entry.get("name", "")
                set_slug = entry.get("set_slug", "unknown")
                card_num = entry.get("card_num", "")

                hash_ = await fetch_pc_image_hash(session, page_url, semaphore)
                if hash_:
                    ok = await download_and_resize(session, hash_, img_dest, semaphore)
                    if ok:
                        downloaded += 1
                        manifest[card_id] = _make_manifest_entry(
                            name, set_slug, pc_id, card_num, img_dest, page_url)
                pbar.update(1)

    return downloaded


def _make_manifest_entry(name, set_slug, pc_id, card_num, img_dest, pc_url):
    return {
        "name": name,
        "set_id": f"pc-{set_slug}",
        "set_name": set_slug.replace("-", " ").title(),
        "local_id": card_num.split("/")[0].strip() if card_num else str(pc_id),
        "series": "pc",
        "rarity": "",
        "category": "",
        "image_path": str(img_dest.relative_to(PROJECT_ROOT)),
        "image_base_url": "",
        "language": "ja" if "japanese" in set_slug or "korean" in set_slug else "en",
        "pc_url": pc_url,
        "pc_id": pc_id,
    }


# ── Method C ──────────────────────────────────────────────────────────────────

async def dl_tcg_or_pc(session: aiohttp.ClientSession,
                        pid: int, dest: Path, pc_url: str,
                        tcg_sem: asyncio.Semaphore,
                        pc_sem: asyncio.Semaphore) -> bool:
    """Try TCGPlayer first; if 404 fall back to PriceCharting page scrape."""
    tcg_img_url = f"https://product-images.tcgplayer.com/fit-in/600x825/{pid}.jpg"

    # ── TCGPlayer attempt ──
    async with tcg_sem:
        for attempt in range(3):
            try:
                async with session.get(tcg_img_url,
                                       timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        data = await resp.read()
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                        return True
                    if resp.status == 404:
                        break  # fall through to PC
            except Exception:
                if attempt < 2:
                    await asyncio.sleep(1)

    # ── PriceCharting fallback ──
    if not pc_url:
        return False
    hash_ = await fetch_pc_image_hash(session, pc_url, pc_sem)
    if not hash_:
        return False
    return await download_and_resize(session, hash_, dest, pc_sem)


async def run_method_c(candidates: list[tuple], dry_run: bool) -> int:
    """Try TCGPlayer image; fall back to PriceCharting scrape on 404."""
    print(f"    To download: {len(candidates):,}")
    if dry_run or not candidates:
        return 0

    tcg_sem = asyncio.Semaphore(TCG_CONCURRENT)
    pc_sem  = asyncio.Semaphore(PC_CONCURRENT)
    downloaded = 0
    async with aiohttp.ClientSession(headers={"User-Agent": "PokéScanner/1.0"}) as session:
        tasks = [
            dl_tcg_or_pc(session, pid, dest, pc_url, tcg_sem, pc_sem)
            for pid, dest, pc_url in candidates
        ]
        with tqdm(total=len(tasks), desc="  [C] Downloading", unit="img") as pbar:
            for coro in asyncio.as_completed(tasks):
                if await coro:
                    downloaded += 1
                pbar.update(1)
    return downloaded


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-b", action="store_true")
    parser.add_argument("--method-c", action="store_true")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Count only — no downloads or file writes")
    args = parser.parse_args()
    run_b = args.method_b or (not args.method_b and not args.method_c)
    run_c = args.method_c or (not args.method_b and not args.method_c)

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  PokéScanner — PriceCharting Extras Downloader        ║")
    print("║  Products filtered at download time (no YOLO needed)  ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    manifest = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH) as f:
            manifest = json.load(f)
    print(f"  Manifest: {len(manifest):,} cards")

    b_downloaded = c_downloaded = 0

    # ── Method B ─────────────────────────────────────────────────
    if run_b:
        print()
        print("  ── Method B: Unmapped PriceCharting cards ──────────────")
        if not UNMAPPED_PATH.exists():
            print(f"  ✗ {UNMAPPED_PATH.name} not found — skipping")
        else:
            with open(UNMAPPED_PATH) as f:
                unmapped = json.load(f)
            print(f"  Total unmapped PC entries: {len(unmapped):,}")
            b_downloaded = asyncio.run(run_method_b(unmapped, manifest, args.dry_run))
            print(f"  Downloaded: {b_downloaded:,}")

    # ── Method C ─────────────────────────────────────────────────
    if run_c:
        print()
        print("  ── Method C: Missing TCGPlayer images (PC-mapped) ───────")
        if not PC_MAPPING_PATH.exists() or not TCGCSV_MAP_PATH.exists():
            print("  ✗ Mapping files not found — skipping")
        else:
            with open(PC_MAPPING_PATH) as f:
                pc_map = json.load(f)
            with open(TCGCSV_MAP_PATH) as f:
                tcgcsv_map = json.load(f)

            pid_to_cardid = {str(v["productId"]): k for k, v in tcgcsv_map.items()}
            candidates = []
            for pid, pc_entry in pc_map.items():
                card_id = pid_to_cardid.get(pid)
                if not card_id:
                    continue
                info     = manifest.get(card_id, {})
                img      = info.get("image_path", "")
                img_dest = PROJECT_ROOT / img if img else None
                if not img_dest or not img_dest.exists():
                    if not img_dest:
                        img_dest = CARD_IMAGES_DIR / "_tcg" / f"{pid}.jpg"
                    pc_url = pc_entry.get("url", "") if isinstance(pc_entry, dict) else ""
                    candidates.append((int(pid), img_dest, pc_url))

            c_downloaded = asyncio.run(run_method_c(candidates, args.dry_run))
            print(f"  Downloaded: {c_downloaded:,}")

    # ── Save manifest ─────────────────────────────────────────────
    if not args.dry_run and (b_downloaded or run_b):
        with open(MANIFEST_PATH, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"\n  Manifest saved: {len(manifest):,} total cards")

    # ── Summary ───────────────────────────────────────────────────
    en  = sum(1 for k in manifest if k.startswith("en-tcg-"))
    jp  = sum(1 for k in manifest if k.startswith("jp-tcg-"))
    pc  = sum(1 for k in manifest if k.startswith("pc-"))
    oth = len(manifest) - en - jp - pc

    print()
    print("  ═══ COMPLETE ═══")
    print(f"  English (TCGPlayer):    {en:>7,}")
    print(f"  Japanese (TCGPlayer):   {jp:>7,}")
    print(f"  PC Extras (Method B):   {pc:>7,}")
    print(f"  Other:                  {oth:>7,}")
    print(f"  Total manifest:         {len(manifest):>7,}")
    if args.dry_run:
        print("\n  (dry-run — nothing written)")
    else:
        print("\n  Next: py scripts/data/build_db.py --rebuild && py scripts/index/build_embeddings.py")


if __name__ == "__main__":
    main()
