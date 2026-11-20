# -*- coding: utf-8 -*-
"""
PokeScannerr -- PriceCharting ID Mapper (v4 - Safe Mode)
Safer version: 3 workers + stronger Cloudflare backoffs
"""

import json
import time
import re
import argparse
import random
import sys
import io
from pathlib import Path
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed

from curl_cffi import requests as curl_requests

import requests
from bs4 import BeautifulSoup

# Force UTF-8 and unbuffered output (critical when redirected)
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

print("=== PriceCharting Scraper Started ===", flush=True)

PROJECT_ROOT  = Path(__file__).resolve().parents[2]
MAPPING_PATH  = PROJECT_ROOT / "data" / "prices" / "pricecharting_mapping.json"
PROGRESS_PATH = PROJECT_ROOT / "data" / "prices" / "pricecharting_progress.json"

BASE_URL      = "https://www.pricecharting.com"
CATEGORY_URL  = f"{BASE_URL}/category/pokemon-cards"

VARIANT_TYPE_MAP = [
    (re.compile(r'reverse[\s\-]?holo',    re.I), "reverse_holo"),
    (re.compile(r'cosmos[\s\-]?holo',     re.I), "cosmos_holo"),
    (re.compile(r'galaxy[\s\-]?holo',     re.I), "galaxy_holo"),
    (re.compile(r'cracked[\s\-]?ice',     re.I), "cracked_ice"),
    (re.compile(r'master[\s\-]?ball',     re.I), "master_ball"),
    (re.compile(r'poke[\s\-]?ball',       re.I), "poke_ball"),
    (re.compile(r'gold[\s\-]?stamp',      re.I), "gold_stamp"),
    (re.compile(r'trainer[\s\-]?gallery', re.I), "trainer_gallery"),
    (re.compile(r'alternate[\s\-]?art',   re.I), "alternate_art"),
    (re.compile(r'full[\s\-]?art',        re.I), "full_art"),
    (re.compile(r'secret[\s\-]?rare',     re.I), "secret_rare"),
    (re.compile(r'hyper[\s\-]?rare',      re.I), "hyper_rare"),
    (re.compile(r'1st[\s\-]?edition',     re.I), "first_edition"),
    (re.compile(r'shadowless',            re.I), "shadowless"),
    (re.compile(r'prerelease',            re.I), "prerelease"),
    (re.compile(r'\bstaff\b',             re.I), "staff"),
    (re.compile(r'\bstamped\b',           re.I), "stamped"),
    (re.compile(r'\bholo\b',              re.I), "holo"),
    (re.compile(r'prize[\s\-]?pack', re.I), "prize_pack"),
    (re.compile(r'league[\s\-]?promo', re.I), "league_promo"),
    (re.compile(r'play[\s\-]?pokemon', re.I), "play_pokemon"),
    (re.compile(r'worlds?', re.I), "worlds"),
    (re.compile(r'championship', re.I), "championship"),
    (re.compile(r'error', re.I), "error"),
]

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0",
]

SESSION = curl_requests.Session()
SESSION.impersonate = "chrome110"


def is_cloudflare_challenge(html: str) -> bool:
    if not html:
        return False
    lower = html.lower()
    phrases = [
        "just a moment", "attention required", "checking your browser",
        "please wait", "security check", "cf-chl", "cloudflare turnstile",
        "ray id", "access denied", "captcha", "turnstile", "verifying you are human"
    ]
    return any(phrase in lower for phrase in phrases)


def _headers(referer: str = BASE_URL) -> dict:
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": referer,
        "DNT": "1",
    }


def fetch(url: str, params: dict = None, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            resp = SESSION.get(
                url,
                params=params,
                timeout=20,
                headers=_headers(url),
                impersonate="chrome110"
            )

            text = resp.text

            if resp.status_code == 200:
                if is_cloudflare_challenge(text):
                    wait = random.uniform(60, 120) * (attempt + 1)
                    print(f" Cloudflare challenge → sleeping {wait:.0f}s")
                    time.sleep(wait)
                    continue
                if len(text) < 5000:
                    # Cloudflare often returns tiny challenge pages
                    print(" Suspicious short response → retrying")
                    time.sleep(random.uniform(10, 25))
                    continue
                return text

            elif resp.status_code in (403, 429, 503):
                wait = random.uniform(20, 60) * (attempt + 1)
                print(f" {resp.status_code} → backoff {wait:.0f}s")
                time.sleep(wait)

            else:
                return None

        except Exception as e:
            if attempt < retries - 1:
                time.sleep(random.uniform(2, 5))
            else:
                print(f"Fetch failed: {e}")

    return None


# ---------------------------------------------------------------------------
# Rest of the functions (unchanged except minor print improvements)
# ---------------------------------------------------------------------------

def extract_variant_type(name: str) -> str | None:
    for pattern, variant_type in VARIANT_TYPE_MAP:
        if pattern.search(name):
            return variant_type
    return None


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


def get_all_set_urls() -> list[dict]:
    print("  Fetching set list from PriceCharting...", flush=True)
    html = fetch(CATEGORY_URL)
    if not html:
        print("  Failed to fetch category page", flush=True)
        return []
    soup = BeautifulSoup(html, "html.parser")
    seen, sets = set(), []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.startswith("/console/pokemon-"):
            continue
        full = BASE_URL + href
        if full in seen:
            continue
        seen.add(full)
        sets.append({
            "name": a.get_text(strip=True) or href.split("/")[-1],
            "url": full,
            "slug": href.split("/")[-1],
        })
    print(f"  Found {len(sets)} sets", flush=True)
    return sets


def get_all_products(set_url: str) -> list[dict]:
    html = fetch(set_url)
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    form = soup.find(class_="js-next-page")

    if not form:
        return _products_from_html(soup, set_url)

    form_params = {
        inp["name"]: inp.get("value", "")
        for inp in form.find_all("input", attrs={"name": True})
        if inp["name"] != "submit"
    }

    products = _products_from_html(soup, set_url)
    seen_ids = {p["id"] for p in products}

    cursor = form_params.get("cursor", "150")
    release_date = form_params.get("release-date", str(date.today()))
    sort_val = form_params.get("sort", "")
    when_val = form_params.get("when", "none")

    while cursor:
        params = {"sort": sort_val, "when": when_val, "release-date": release_date, "cursor": cursor, "format": "json"}
        raw = fetch(set_url, params=params)
        if not raw:
            break
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            break

        for p in data.get("products", []):
            if p["id"] not in seen_ids:
                products.append({
                    "id": p["id"],
                    "productName": p.get("productName", ""),
                    "productUri": p.get("productUri", ""),
                    "consoleUri": p.get("consoleUri", ""),
                })
                seen_ids.add(p["id"])

        cursor = data.get("cursor")

    return products


def _products_from_html(soup: BeautifulSoup, set_url: str) -> list[dict]:
    slug = set_url.rstrip("/").split("/")[-1]
    products = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if f"/game/{slug}/" not in href or "#" in href:
            continue
        full = BASE_URL + href if href.startswith("/") else href
        uri = full.split(f"/game/{slug}/")[-1].rstrip("/")
        if uri in seen:
            continue
        seen.add(uri)
        products.append({
            "id": None,
            "productName": a.get_text(strip=True),
            "productUri": uri,
            "consoleUri": slug,
        })
    return products


def parse_card_page(url: str) -> dict:
    html = fetch(url)
    if not html:
        return {}

    soup = BeautifulSoup(html, "html.parser")
    result = {}

    h1 = soup.find("h1")
    if h1:
        result["name"] = h1.get_text(strip=True)

    for td in soup.find_all("td", class_="title"):
        label = td.get_text(strip=True).lower()
        val_td = td.find_next_sibling("td", class_="details")
        if not val_td:
            continue
        value = val_td.get_text(strip=True)
        if not value or value.lower() in ("none", "n/a", ""):
            continue
        if "tcgplayer id" in label:
            try:
                result["tcgplayer_id"] = int(value)
            except ValueError:
                pass
        elif "pricecharting id" in label:
            try:
                result["pricecharting_id"] = int(value)
            except ValueError:
                pass

    # Regex fallbacks
    if "pricecharting_id" not in result:
        m = re.search(r"PriceCharting ID.*?<td[^>]*>\s*(\d+)", html, re.DOTALL)
        if m:
            result["pricecharting_id"] = int(m.group(1))
    if "tcgplayer_id" not in result:
        m = re.search(r"TCGPlayer ID.*?<td[^>]*>\s*(\d+)", html, re.DOTALL)
        if m:
            result["tcgplayer_id"] = int(m.group(1))

    return result


def base_card_number(product_name: str) -> str | None:
    m = re.search(r"#(\d+[A-Za-z]*)", product_name)
    return m.group(1) if m else None


def load_mapping() -> dict:
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            return json.load(f)
    return {}


def save_mapping(mapping: dict):
    MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MAPPING_PATH, "w") as f:
        json.dump(mapping, f, indent=2)


def load_progress() -> dict:
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    return {"completed_sets": []}


def save_progress(progress: dict):
    with open(PROGRESS_PATH, "w") as f:
        json.dump(progress, f)


def migrate_broken_variants(mapping: dict) -> int:
    broken_keys = [k for k, v in mapping.items() if "_pc_" in k and "variant_of" in v]
    count = 0
    for old_key in broken_keys:
        v = mapping[old_key]
        base_key = v.get("variant_of")
        if not base_key or base_key not in mapping:
            continue
        variant_type = extract_variant_type(v.get("name", "")) or "variant"
        if _add_variant(mapping, base_key, variant_type, v["pricecharting_id"], v.get("name", ""), v.get("url", "")):
            del mapping[old_key]
            count += 1
    return count


def _all_mapped_urls(mapping: dict) -> set[str]:
    urls = set()
    for v in mapping.values():
        if isinstance(v, dict):
            if "url" in v:
                urls.add(v["url"])
            for variant in v.get("variants", {}).values():
                if "url" in variant:
                    urls.add(variant["url"])
    return urls


def _all_mapped_pc_ids(mapping: dict) -> set[str]:
    ids = set()
    for v in mapping.values():
        if isinstance(v, dict):
            if "pricecharting_id" in v:
                ids.add(str(v["pricecharting_id"]))
            for variant in v.get("variants", {}).values():
                if "pricecharting_id" in variant:
                    ids.add(str(variant["pricecharting_id"]))
    return ids


def print_stats(mapping: dict):
    from collections import Counter
    consoles = Counter()
    total_variants = 0
    for v in mapping.values():
        if not isinstance(v, dict):
            continue
        m = re.search(r"/game/([^/]+)/", v.get("url", ""))
        if m:
            consoles[m.group(1)] += 1
        total_variants += len(v.get("variants", {}))

    print(f"\n  Mapping stats:")
    print(f"    Total base entries : {len(mapping):,}")
    print(f"    Total variants     : {total_variants:,}")
    print(f"    Unique consoles    : {len(consoles)}")
    if consoles:
        print(f"    Max per console    : {max(consoles.values())}")
        print(f"    Avg per console    : {sum(consoles.values())/len(consoles):.0f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build TCGPlayer -> PriceCharting ID mapping")
    parser.add_argument("--test",    action="store_true")
    parser.add_argument("--set",     type=str)
    parser.add_argument("--workers", type=int, default=3, help="Concurrent workers (3 is safer)")
    parser.add_argument("--stats",   action="store_true")
    args = parser.parse_args()

    print("+------------------------------------------------------+")
    print("|  PriceCharting ID Mapper v4 - SAFE MODE              |")
    print("|  3 workers + Strong Cloudflare backoffs              |")
    print("+------------------------------------------------------+")
    print(f"  Using {args.workers} concurrent workers", flush=True)

    mapping = load_mapping()
    print(f"  Loaded existing mapping : {len(mapping):,} entries", flush=True)

    migrated = migrate_broken_variants(mapping)
    if migrated:
        print(f"  Migrated old variants   : {migrated}", flush=True)
        save_mapping(mapping)

    if args.stats:
        print_stats(mapping)
        return

    mapped_urls   = _all_mapped_urls(mapping)
    mapped_pc_ids = _all_mapped_pc_ids(mapping)

    progress = load_progress()
    completed_sets = set(progress.get("completed_sets", []))

    set_list = get_all_set_urls()
    if not set_list:
        return

    if args.set:
        flt = args.set.lower()
        set_list = [s for s in set_list if flt in s["name"].lower() or flt in s["slug"].lower()]

    if args.test:
        set_list = set_list[:3]

    pending = [s for s in set_list if s["url"] not in completed_sets]
    print(f"  Sets to process: {len(pending)}", flush=True)

    total_new = 0
    total_variant_matched = 0
    start_time = time.time()

    for set_idx, set_info in enumerate(pending):
        set_name = set_info["name"]
        set_url  = set_info["url"]
        slug     = set_info["slug"]

        print(f"\n  [{set_idx+1}/{len(pending)}] {set_name}", flush=True)

        time.sleep(random.uniform(0.5, 1.2))
        products = get_all_products(set_url)

        if not products:
            print("    No products found - skipping set", flush=True)
            completed_sets.add(set_url)
            save_progress({"completed_sets": list(completed_sets)})
            continue

        unmapped = [
            p for p in products
            if f"{BASE_URL}/game/{p['consoleUri']}/{p['productUri']}" not in mapped_urls
            and (p["id"] is None or str(p["id"]) not in mapped_pc_ids)
        ]

        if args.test:
            unmapped = unmapped[:15]

        print(f"    {len(products)} products | {len(unmapped)} unmapped to fetch", flush=True)

        if not unmapped:
            completed_sets.add(set_url)
            save_progress({"completed_sets": list(completed_sets)})
            continue

        number_to_tcg: dict[str, int] = {}
        for k, v in mapping.items():
            if isinstance(v, dict) and f"/game/{slug}/" in v.get("url", ""):
                card_num = base_card_number(v.get("name", ""))
                if card_num:
                    try:
                        number_to_tcg[card_num] = int(k)
                    except ValueError:
                        pass

        set_new = 0
        set_variant = 0
        set_no_tcg = 0
        deferred_variants: list[dict] = []

        def process_card(product):
            card_url = f"{BASE_URL}/game/{product['consoleUri']}/{product['productUri']}"

            # tiny jitter (not human delay, just de-sync threads)
            time.sleep(random.uniform(0.02, 0.08))

            for attempt in range(2):
                details = parse_card_page(card_url)
                if details:
                    return product, details, product.get("id")

                time.sleep(random.uniform(3, 8))

            return product, {}, product.get("id")

        print(f"    Processing {len(unmapped)} cards with {args.workers} workers...", flush=True)

        processed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_product = {executor.submit(process_card, p): p for p in unmapped}

            for future in as_completed(future_to_product):
                product, details, pc_id_from_api = future.result()
                processed += 1

                if not details:
                    if processed % 15 == 0:
                        time.sleep(random.uniform(2.0, 4.0))
                    continue

                tcg_id = details.get("tcgplayer_id")
                pc_id  = details.get("pricecharting_id") or (int(pc_id_from_api) if pc_id_from_api else None)
                name   = details.get("name", product.get("productName", ""))
                card_url = f"{BASE_URL}/game/{product['consoleUri']}/{product['productUri']}"

                if not pc_id:
                    if processed % 15 == 0:
                        time.sleep(random.uniform(2.0, 4.0))
                    continue

                # Mapping logic (same as before)
                if tcg_id:
                    key = str(tcg_id)
                    existing = mapping.get(key)

                    if existing and existing.get("pricecharting_id") == pc_id:
                        mapped_urls.add(card_url)
                    elif existing and existing.get("pricecharting_id") != pc_id:
                        new_is_variant = extract_variant_type(name) is not None
                        base_is_variant = extract_variant_type(existing.get("name", "")) is not None

                        if new_is_variant:
                            variant_type = extract_variant_type(name) or f"variant_{pc_id}"
                            _add_variant(mapping, key, variant_type, pc_id, name, card_url)
                            mapped_urls.add(card_url)
                            mapped_pc_ids.add(str(pc_id))
                            set_variant += 1
                            total_variant_matched += 1
                        elif base_is_variant:
                            old_variant_type = extract_variant_type(existing["name"]) or f"variant_{existing['pricecharting_id']}"
                            existing_variants = existing.get("variants", {})
                            existing_variants[old_variant_type] = {
                                "pricecharting_id": existing["pricecharting_id"],
                                "name": existing["name"],
                                "url": existing["url"],
                            }
                            mapping[key] = {
                                "pricecharting_id": pc_id,
                                "name": name,
                                "url": card_url,
                                "variants": existing_variants,
                            }
                            mapped_urls.add(card_url)
                            mapped_pc_ids.add(str(pc_id))
                            card_num = base_card_number(name)
                            if card_num:
                                number_to_tcg[card_num] = tcg_id
                            set_new += 1
                            total_new += 1
                        else:
                            variant_type = f"alt_{pc_id}"
                            _add_variant(mapping, key, variant_type, pc_id, name, card_url)
                            mapped_urls.add(card_url)
                            mapped_pc_ids.add(str(pc_id))
                            set_variant += 1
                            total_variant_matched += 1
                    else:
                        mapping[key] = {"pricecharting_id": pc_id, "name": name, "url": card_url}
                        mapped_urls.add(card_url)
                        mapped_pc_ids.add(str(pc_id))
                        card_num = base_card_number(name)
                        if card_num:
                            number_to_tcg[card_num] = tcg_id
                        set_new += 1
                        total_new += 1
                else:
                    card_num = base_card_number(name or product.get("productName", ""))
                    fallback_tcg = number_to_tcg.get(card_num) if card_num else None
                    if fallback_tcg:
                        variant_type = extract_variant_type(name) or f"variant_{pc_id}"
                        _add_variant(mapping, str(fallback_tcg), variant_type, pc_id, name, card_url)
                        mapped_urls.add(card_url)
                        mapped_pc_ids.add(str(pc_id))
                        set_variant += 1
                        total_variant_matched += 1
                    elif card_num:
                        deferred_variants.append({
                            "card_num": card_num,
                            "pc_id": pc_id,
                            "name": name,
                            "url": card_url,
                        })
                    else:
                        set_no_tcg += 1
                        mapped_urls.add(card_url)

                if processed % 15 == 0:
                    pause = random.uniform(2.5, 5.0)
                    print(f"    Batch pause after {processed} cards - sleeping {pause:.1f}s", flush=True)
                    time.sleep(pause)

                if processed % 60 == 0:
                    elapsed = time.time() - start_time
                    rate = (total_new + total_variant_matched) / elapsed if elapsed > 0 else 0
                    print(f"    [{processed}/{len(unmapped)}] +{set_new} new | +{set_variant} var | {rate:.2f}/s", flush=True)

                if (total_new + total_variant_matched) % 300 == 0:
                    save_mapping(mapping)

        # Resolve deferred variants
        for dv in deferred_variants:
            fallback = number_to_tcg.get(dv["card_num"])
            if fallback:
                variant_type = extract_variant_type(dv["name"]) or f"variant_{dv['pc_id']}"
                _add_variant(mapping, str(fallback), variant_type, dv["pc_id"], dv["name"], dv["url"])
                mapped_urls.add(dv["url"])
                mapped_pc_ids.add(str(dv["pc_id"]))
                set_variant += 1
                total_variant_matched += 1

        print(f"    Set done -> +{set_new} new | +{set_variant} variants | {set_no_tcg} no TCG", flush=True)

        if not args.test:
            completed_sets.add(set_url)
        save_progress({"completed_sets": list(completed_sets)})
        save_mapping(mapping)

    elapsed = time.time() - start_time
    print(f"\n{'='*65}")
    print("COMPLETE")
    print(f"Time: {elapsed/3600:.1f}h ({elapsed:.0f}s)")
    print(f"New mappings: {total_new:,} | Variants: {total_variant_matched:,}")
    print(f"Avg rate: {(total_new + total_variant_matched)/elapsed:.2f} cards/sec")
    print_stats(mapping)

    if not args.test and not args.set and PROGRESS_PATH.exists():
        PROGRESS_PATH.unlink()


if __name__ == "__main__":
    main()