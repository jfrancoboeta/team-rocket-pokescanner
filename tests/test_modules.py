"""Import and unit checks for the runtime package. Heavy deps are skipped if absent."""
import json
from dataclasses import asdict

import pytest


def test_cli_imports_and_wires_all_modes():
    from pokescanner import cli
    for name in ("run_scanner", "run_demo", "run_slab_test", "run_slab_price_test",
                 "select_roi_interactive", "load_settings", "check_data_ready"):
        assert callable(getattr(cli, name)), name


def test_settings_load():
    from pokescanner.app.startup import load_settings
    s = load_settings()
    assert s["recognition"]["clip_model"] == "ViT-H-14"
    assert s["overlay"]["websocket_port"] == 8765


def test_overlay_payload_serialises():
    pytest.importorskip("fastapi")
    from pokescanner.overlay.server import OverlayCard, OverlayUpdate
    card = OverlayCard(card_id="x", name="Pikachu", set_name="Base", rarity="Common",
                       confidence=0.93, market_price="$1.00", image_url="/card-image/a/b")
    upd = OverlayUpdate(matches=[asdict(card)], pipeline_ms=12.3, timestamp=0.0)
    payload = json.loads(json.dumps(asdict(upd)))
    assert payload["matches"][0]["name"] == "Pikachu"
    assert payload["shipping_cost"] == 1.00


def test_overlay_server_serves_html():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from pokescanner.overlay.server import OverlayServer
    client = TestClient(OverlayServer().app)
    r = client.get("/")
    assert r.status_code == 200
    assert "overlay.html not found" not in r.text
    assert "<html" in r.text.lower()


def test_grade_names_table():
    from pokescanner.pricing.slab_prices import GRADE_NAMES
    assert GRADE_NAMES  # used by the scanner for grade_name display


def test_slab_ocr_imports_lazily():
    # easyocr is imported inside the class, so the module must import without it
    import pokescanner.recognition.slab_ocr as m
    assert hasattr(m, "SlabOCR")
