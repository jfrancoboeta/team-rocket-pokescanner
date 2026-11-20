"""Structural checks: paths, file locations and script roots. No GPU, no data needed."""
import ast
import py_compile
from pathlib import Path

import pytest

from pokescanner import paths

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "scripts").glob("*/*.py"))


def test_project_root_is_repo_root():
    assert paths.PROJECT_ROOT == ROOT
    assert (paths.PROJECT_ROOT / "main.py").exists()
    assert paths.CONFIGS_DIR.is_dir()


def test_overlay_assets_where_runtime_expects_them():
    # server.py serves static/overlay.html; scanner.py launches qt_overlay.py by path
    assert (ROOT / "pokescanner" / "overlay" / "static" / "overlay.html").exists()
    assert (ROOT / "pokescanner" / "overlay" / "qt_overlay.py").exists()


def test_price_refresh_subprocess_target_exists():
    assert (paths.SCRIPTS_DIR / "data" / "fetch_tcgcsv_prices.py").exists()


def test_committed_runtime_assets_present():
    for rel in ["configs/settings.json", "data/slab_manifest.json", "data/prices/pc_blocklist.json",
                "data/slab_logos/UNKNOWN.png", "data/slab_embeddings/faiss_index.bin"]:
        assert (ROOT / rel).exists(), rel


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_script_compiles(script):
    py_compile.compile(str(script), doraise=True)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_script_project_root_points_at_repo(script):
    """Every script that defines a root must resolve to the repository root."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PROJECT_ROOT" for t in node.targets
        ):
            expr = ast.unparse(node.value)
            resolved = eval(expr, {"Path": Path, "__file__": str(script)})
            assert resolved == ROOT, f"{script.name}: {expr} -> {resolved}"


def test_no_references_to_old_layout():
    for py in list((ROOT / "pokescanner").rglob("*.py")) + SCRIPTS + [ROOT / "main.py"]:
        text = py.read_text(encoding="utf-8")
        assert "from src." not in text, py
        assert '"src", "overlay"' not in text, py
