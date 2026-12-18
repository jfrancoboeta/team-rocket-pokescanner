"""Unit tests for the data pipeline. No GPU, network or data bundle needed."""
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str):
    path = ROOT / rel_path
    name = "_script_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def downloaders():
    pytest.importorskip("aiohttp")
    pytest.importorskip("requests")
    pytest.importorskip("tqdm")
    en = _load_script("scripts/data/download_all_en.py")
    jp = _load_script("scripts/data/download_tcgcsv_jp.py")
    return {"en": en.is_product, "jp": jp._is_product, "en_mod": en, "jp_mod": jp}


@pytest.fixture(scope="module")
def build_db():
    return _load_script("scripts/data/build_db.py")


@pytest.fixture(scope="module")
def audit():
    return _load_script("scripts/cleaning/audit_dataset.py")


# ── Product filter ──────────────────────────────────────

FILTERED = [
    "Scarlet & Violet Booster Box",
    "Paldea Evolved Booster Pack",
    "Obsidian Flames Elite Trainer Box",
    "Charizard ex Premium Collection",
    "Pikachu Mini Tin",
    "Lost Origin Checklane Blister",
    "Pokemon Collector Chest Tin",
    "Mew Tin",
    "Crown Zenith Booster Bundle",
    "Build & Battle Box",
]

KEPT = [
    "Charizard ex",
    "Professor's Research",
    "Pikachu (Box Topper)",
    "Mewtwo - Box Topper",
    "Booster Box Promo #SWSH001",
    "Tin promo card #ABC",
    "Boxer",
]


@pytest.mark.parametrize("lang", ["en", "jp"])
@pytest.mark.parametrize("name", FILTERED)
def test_sealed_products_are_filtered(downloaders, lang, name):
    assert downloaders[lang](name, "") is True


@pytest.mark.parametrize("lang", ["en", "jp"])
@pytest.mark.parametrize("name", KEPT)
def test_cards_are_kept(downloaders, lang, name):
    assert downloaders[lang](name, "") is False


@pytest.mark.parametrize("lang", ["en", "jp"])
@pytest.mark.parametrize("name", FILTERED)
def test_card_number_is_never_filtered(downloaders, lang, name):
    assert downloaders[lang](name, "001/198") is False


@pytest.mark.parametrize("lang", ["en", "jp"])
def test_en_and_jp_filters_agree(downloaders, lang):
    other = "jp" if lang == "en" else "en"
    for name in FILTERED + KEPT:
        assert downloaders[lang](name, "") == downloaders[other](name, "")


# ── TCGCSV product fields ───────────────────────────────

@pytest.mark.parametrize("lang", ["en_mod", "jp_mod"])
def test_null_clean_name_falls_back_to_name(downloaders, lang):
    # Regression for d0759ec: product 489339 had "cleanName": null
    mod = downloaders[lang]
    product = {"productId": 489339, "cleanName": None, "name": "Astral Radiance Blister"}
    assert mod.product_name(product) == "Astral Radiance Blister"


@pytest.mark.parametrize("lang", ["en_mod", "jp_mod"])
def test_product_name_prefers_clean_name_and_handles_missing(downloaders, lang):
    mod = downloaders[lang]
    assert mod.product_name({"cleanName": "Pikachu", "name": "Pikachu - 025/198"}) == "Pikachu"
    assert mod.product_name({"cleanName": None, "name": None}) == ""
    assert mod.product_name({}) == ""


@pytest.mark.parametrize("lang", ["en_mod", "jp_mod"])
def test_product_card_number(downloaders, lang):
    mod = downloaders[lang]
    ext = [{"name": "Rarity", "value": "Rare"}, {"name": "Number", "value": "025/198"}]
    assert mod.product_card_number({"extendedData": ext}) == "025/198"
    assert mod.product_card_number({"extendedData": [{"name": "Number", "value": None}]}) == ""
    assert mod.product_card_number({}) == ""


# ── build_db.py ─────────────────────────────────────────

FAKE_MANIFEST = {
    "en-tcg-1-100": {"name": "Charizard ex", "set_id": "en-1", "set_name": "Obsidian Flames",
                     "local_id": "125", "series": "sv", "image_path": "data/card_images/a/100.jpg"},
    "en-tcg-1-101": {"name": "Pikachu", "set_id": "en-1", "set_name": "Obsidian Flames",
                     "local_id": "62", "series": "sv", "image_path": "data/card_images/a/101.jpg"},
    "jp-tcg-2-200": {"name": None, "set_id": "jp-2", "set_name": "[JP] Ruler of the Black Flame",
                     "local_id": "66", "series": "jp", "image_path": "data/card_images/b/200.jpg"},
}


@pytest.fixture
def tiny_db(tmp_path, monkeypatch, build_db):
    manifest_path = tmp_path / "card_manifest.json"
    manifest_path.write_text(json.dumps(FAKE_MANIFEST), encoding="utf-8")
    db_path = tmp_path / "prices" / "pokescanner.db"
    monkeypatch.setattr(build_db, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(build_db, "DETAILED_PATH", tmp_path / "missing_detailed.json")
    monkeypatch.setattr(build_db, "DB_PATH", db_path)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["build_db.py", *args])
        build_db.main()
        return db_path

    return run


def _add_price(db_path, card_id, variant, market):
    conn = sqlite3.connect(str(db_path))
    conn.execute("INSERT OR REPLACE INTO prices (card_id, variant, source, market_price) "
                 "VALUES (?, ?, 'tcgplayer', ?)", (card_id, variant, market))
    conn.commit()
    conn.close()


def _count(db_path, table):
    conn = sqlite3.connect(str(db_path))
    n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    conn.close()
    return n


def test_build_db_inserts_manifest_cards(tiny_db):
    db_path = tiny_db()
    assert _count(db_path, "cards") == 3
    conn = sqlite3.connect(str(db_path))
    rows = dict(conn.execute("SELECT card_id, name FROM cards").fetchall())
    conn.close()
    assert rows["en-tcg-1-100"] == "Charizard ex"
    assert rows["jp-tcg-2-200"] == "Unknown"  # null name must not break the NOT NULL column


def test_plain_build_keeps_prices(tiny_db):
    db_path = tiny_db()
    _add_price(db_path, "en-tcg-1-100", "holofoil", 42.0)
    tiny_db()
    assert _count(db_path, "prices") == 1
    assert _count(db_path, "cards") == 3


def test_rebuild_wipes_prices(tiny_db):
    db_path = tiny_db()
    _add_price(db_path, "en-tcg-1-100", "holofoil", 42.0)
    tiny_db("--rebuild")
    assert _count(db_path, "prices") == 0
    assert _count(db_path, "cards") == 3


# ── price_db.py ─────────────────────────────────────────

@pytest.fixture
def price_db(tiny_db):
    from pokescanner.pricing.price_db import PriceDB
    db_path = tiny_db()
    _add_price(db_path, "en-tcg-1-100", "normal", 10.0)
    _add_price(db_path, "en-tcg-1-100", "holofoil", 42.0)
    _add_price(db_path, "en-tcg-1-101", "reverseHolofoil", 3.5)
    return PriceDB(db_path)


def test_lookup(price_db):
    card = price_db.lookup("en-tcg-1-100")
    assert card.name == "Charizard ex"
    assert card.set_name == "Obsidian Flames"
    assert set(card.prices) == {"normal", "holofoil"}
    assert price_db.lookup("en-tcg-9-999") is None


def test_best_price_prefers_holofoil(price_db):
    best = price_db.get_best_price("en-tcg-1-100")
    assert best.variant == "holofoil"
    assert best.market_price == 42.0
    assert best.display_price == "$42.00"


def test_best_price_other_variants_and_missing(price_db):
    assert price_db.get_best_price("en-tcg-1-101").variant == "reverseHolofoil"
    assert price_db.get_best_price("jp-tcg-2-200") is None  # card without prices
    assert price_db.get_best_price("en-tcg-9-999") is None  # unknown card


def test_price_db_counts(price_db):
    assert price_db.total_cards == 3
    assert price_db.cards_with_prices == 2


def test_price_db_missing_file(tmp_path):
    from pokescanner.pricing.price_db import PriceDB
    with pytest.raises(FileNotFoundError):
        PriceDB(tmp_path / "nope.db")


# ── audit_dataset.py ────────────────────────────────────

@pytest.mark.parametrize("card_id,expected", [
    ("en-tcg-1-100", "en-tcg"),
    ("jp-tcg-2-200", "jp-tcg"),
    ("ja-sv1-001", "ja (TCGdex)"),
    ("pc-12345", "pc (extras)"),
    ("promos-swsh-001", "promos"),
    ("cardback-0", "cardback"),
])
def test_audit_prefix(audit, card_id, expected):
    assert audit.prefix(card_id) == expected


def test_audit_counts(audit, tmp_path):
    for rel in ("data/card_images/a/100.jpg", "data/card_images/b/200.jpg"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"\xff\xd8")
    manifest = dict(FAKE_MANIFEST)
    manifest["pc-5"] = {"name": "No image path", "set_name": "x"}

    counts = audit.count_images(manifest, tmp_path)

    assert counts["total"] == 4
    assert counts["found"] == 2
    assert [m["card_id"] for m in counts["missing"]] == ["en-tcg-1-101", "pc-5"]
    assert dict(counts["by_prefix_total"]) == {"en-tcg": 2, "jp-tcg": 1, "pc (extras)": 1}
    assert dict(counts["by_prefix_found"]) == {"en-tcg": 1, "jp-tcg": 1}
    assert dict(counts["by_prefix_missing"]) == {"en-tcg": 1, "pc (extras)": 1}
    assert counts["found"] + len(counts["missing"]) == counts["total"]
