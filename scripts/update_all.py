"""
PokéScanner — Update everything (new sets + prices + search index)

Runs the maintenance steps from docs/COMMANDS.md §2 in the right order and
stops at the first failure. Embeddings (the slow step) are rebuilt only when
the card manifest actually changed.

Usage:
  py scripts/update_all.py                    # new EN + JP sets, cleanup, DB, prices, re-index if needed
  py scripts/update_all.py --prices-only      # just refresh raw prices (fast)
  py scripts/update_all.py --pricecharting    # also map new sets on PriceCharting (slow, for graded prices)
  py scripts/update_all.py --bundle           # also rebuild the data bundle zip(s) afterwards
  py scripts/update_all.py --force-embeddings # re-index even if no cards changed
  py scripts/update_all.py --dry-run          # print the plan, run nothing
"""
import sys
import time
import hashlib
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "data" / "card_manifest.json"
S = "scripts"


def _fingerprint():
    if not MANIFEST.exists():
        return None
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def _run(step: str, args: list[str], dry: bool) -> None:
    print(f"\n{'═' * 70}\n  ▶ {step}\n    py {' '.join(args)}\n{'═' * 70}", flush=True)
    if dry:
        return
    t = time.time()
    r = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=str(PROJECT_ROOT))
    if r.returncode != 0:
        print(f"\n  ✗ '{step}' failed (exit {r.returncode}). Fix it and re-run; finished steps are safe to repeat.")
        sys.exit(r.returncode)
    print(f"  ✓ {step} ({time.time() - t:.0f}s)", flush=True)


def main():
    p = argparse.ArgumentParser(description="Update card sets, prices and the search index")
    p.add_argument("--prices-only", action="store_true", help="Only refresh raw prices")
    p.add_argument("--skip-jp", action="store_true", help="Skip Japanese sets")
    p.add_argument("--pricecharting", action="store_true", help="Also map new sets on PriceCharting (slow)")
    p.add_argument("--supplementary-prices", action="store_true",
                   help="Also fetch TCGdex prices for cards TCGCSV doesn't cover (slow)")
    p.add_argument("--force-embeddings", action="store_true", help="Rebuild embeddings even if nothing changed")
    p.add_argument("--bundle", action="store_true", help="Rebuild the data bundle zip(s) at the end")
    p.add_argument("--dry-run", action="store_true", help="Print the steps without running them")
    a = p.parse_args()
    dry = a.dry_run
    started = time.time()

    if a.prices_only:
        _run("Refresh raw prices (TCGCSV)", [f"{S}/data/fetch_tcgcsv_prices.py"], dry)
        if a.supplementary_prices:
            _run("Supplementary prices (TCGdex)", [f"{S}/data/refresh_prices.py"], dry)
        print("\n  ✓ Prices updated.")
        return

    before = _fingerprint()

    _run("Download new English sets", [f"{S}/data/download_all_en.py"], dry)
    if not a.skip_jp:
        _run("Download new Japanese sets", [f"{S}/data/download_tcgcsv_jp.py"], dry)
    _run("Remove sealed products", [f"{S}/cleaning/clean_tcg_products.py", "--confirm"], dry)
    _run("Add new cards to the database (keeps prices)", [f"{S}/data/build_db.py"], dry)
    _run("Refresh raw prices (TCGCSV)", [f"{S}/data/fetch_tcgcsv_prices.py"], dry)
    if a.supplementary_prices:
        _run("Supplementary prices (TCGdex)", [f"{S}/data/refresh_prices.py"], dry)
    if a.pricecharting:
        _run("Map new sets on PriceCharting", [f"{S}/data/build_pricecharting_map.py"], dry)
        _run("Clean PriceCharting mapping", [f"{S}/data/fix_mapping.py"], dry)

    changed = dry or _fingerprint() != before
    if changed or a.force_embeddings:
        _run("Rebuild CLIP embeddings + FAISS index (slow)", [f"{S}/index/build_embeddings.py"], dry)
    else:
        print("\n  • No new or removed cards: skipping the embeddings rebuild.")

    _run("Dataset audit", [f"{S}/cleaning/audit_dataset.py"], dry)
    if a.bundle:
        _run("Rebuild data bundle", [f"{S}/setup/make_data_bundle.py"], dry)

    print(f"\n  ✓ All updates finished in {(time.time() - started) / 60:.1f} min.")
    if a.bundle:
        print("    Upload the new zip(s) and commit configs/data_sources.json (docs/COMMANDS.md §8).")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
