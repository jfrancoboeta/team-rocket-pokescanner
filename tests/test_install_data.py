"""Data-bundle installer: download → verify → extract → version marker. Uses a local HTTP server."""
import sys
import json
import hashlib
import zipfile
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "setup"))
import install_data as inst  # noqa: E402

pytest.importorskip("requests")
pytest.importorskip("tqdm")


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated project root + a served bundle containing data/hello.txt."""
    project, served = tmp_path / "proj", tmp_path / "served"
    (project / "configs").mkdir(parents=True)
    served.mkdir()
    zp = served / "bundle.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("data/hello.txt", "hi")
    monkeypatch.setattr(inst, "PROJECT_ROOT", project)
    monkeypatch.setattr(inst, "DATA_DIR", project / "data")
    monkeypatch.setattr(inst, "DIST_DIR", project / "dist")
    monkeypatch.setattr(inst, "LOCAL_SEARCH", [project / "dist"])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(served)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    spec = {"file": "bundle.zip", "url": f"http://127.0.0.1:{srv.server_port}/bundle.zip",
            "size_bytes": zp.stat().st_size, "sha256": hashlib.sha256(zp.read_bytes()).hexdigest()}
    yield SimpleNamespace(project=project, spec=spec)
    srv.shutdown()


def _args(**kw):
    return SimpleNamespace(**{"force": False, "yes": True, "keep_zip": False, **kw})


def test_download_verify_extract_and_skip(env):
    assert inst.install_bundle("core", env.spec, _args())
    assert (env.project / "data" / "hello.txt").read_text() == "hi"
    assert not (env.project / "dist" / "bundle.zip").exists()  # cleaned up
    marker = json.loads((env.project / "data" / ".bundle-core.json").read_text())
    assert marker["sha256"] == env.spec["sha256"]
    (env.project / "data" / "hello.txt").unlink()
    assert inst.install_bundle("core", env.spec, _args())  # up to date → skipped
    assert not (env.project / "data" / "hello.txt").exists()


def test_bad_checksum_rejected(env):
    bad = dict(env.spec, sha256="0" * 64)
    assert inst.install_bundle("core", bad, _args()) is False
    assert not (env.project / "data" / "hello.txt").exists()
    assert not (env.project / "dist" / "bundle.zip").exists()


def test_declined_prompt_downloads_nothing(env, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    assert inst.install_bundle("core", env.spec, _args(yes=False)) is False
    assert not (env.project / "dist").exists()


def test_existing_data_not_redownloaded(env):
    (env.project / "data").mkdir()
    (env.project / "data" / "card_manifest.json").write_text("{}")
    spec = dict(env.spec, url="http://127.0.0.1:9/never", check="data/card_manifest.json")
    assert inst.install_bundle("core", spec, _args())


def test_rejects_entries_outside_data(tmp_path, monkeypatch):
    monkeypatch.setattr(inst, "PROJECT_ROOT", tmp_path)
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../outside.txt", "x")
    with pytest.raises(SystemExit):
        inst.extract(evil)
    assert not (tmp_path.parent / "outside.txt").exists()


class _AuthHandler(_Quiet):
    """Serves files only with 'Authorization: Bearer secret', like a private HF dataset."""

    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer secret":
            self.send_response(401)
            self.end_headers()
            return
        super().do_GET()


@pytest.fixture
def private_env(env, tmp_path, monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_AuthHandler, directory=str(tmp_path / "served")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(inst, "HF_HOSTS", ("127.0.0.1",))  # treat the test server as huggingface.co
    monkeypatch.setattr(inst, "_hf_token", lambda: None)
    env.spec = dict(env.spec, url=f"http://127.0.0.1:{srv.server_port}/bundle.zip")
    yield env
    srv.shutdown()


def test_private_dataset_uses_saved_token(private_env, monkeypatch):
    monkeypatch.setattr(inst, "_hf_token", lambda: "secret")
    assert inst.install_bundle("core", private_env.spec, _args())
    assert (private_env.project / "data" / "hello.txt").exists()


def test_private_dataset_prompts_for_token_then_retries(private_env, monkeypatch):
    asked = []
    monkeypatch.setattr("builtins.input", lambda *_: "y")  # "Download now?"
    monkeypatch.setattr(inst, "_hf_login", lambda interactive: asked.append(interactive) or "secret")
    assert inst.install_bundle("core", private_env.spec, _args(yes=False))
    assert asked == [True]  # first attempt got 401 → asked for a token once → retry succeeded
    assert (private_env.project / "data" / "hello.txt").exists()


def test_private_dataset_without_access_fails_cleanly(private_env, monkeypatch, capsys):
    monkeypatch.setattr(inst, "_hf_login", lambda interactive: "wrong-token")
    assert inst.install_bundle("core", private_env.spec, _args()) is False
    assert "No access to this private Hugging Face dataset" in capsys.readouterr().out
    assert not (private_env.project / "dist" / "bundle.zip").exists()


def test_data_sources_config_is_valid():
    cfg = json.loads((ROOT / "configs" / "data_sources.json").read_text(encoding="utf-8"))
    bundles = cfg["bundles"]
    assert any(b["required"] for b in bundles.values())
    for b in bundles.values():
        assert b["file"].endswith(".zip")
        assert {"url", "size_bytes", "sha256", "check"} <= b.keys()
