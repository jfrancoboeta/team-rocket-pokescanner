"""Latency logging (#2) and the fast-path preprocessing (#3). No GPU, no data."""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from pokescanner.app.latency import FIELDS, FrameTimer, LatencyLog

ROOT = Path(__file__).resolve().parents[1]


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def timer_at(frame_id, t_grab):
    t = FrameTimer(frame_id)
    t.t_grab = t_grab
    return t


def test_frame_timer_marks_and_skip(monkeypatch):
    times = iter([0.0, 0.010, 0.012, 0.040])
    monkeypatch.setattr("pokescanner.app.latency.time.perf_counter", lambda: next(times))
    t = FrameTimer(1)          # grab at 0.000
    t.mark("detect")           # 0.010 → 10 ms
    t.skip()                   # 0.012: untracked 2 ms
    t.mark("encode_crop")      # 0.040 → 28 ms
    assert t.durations["detect"] == pytest.approx(0.010)
    assert t.durations["encode_crop"] == pytest.approx(0.028)


def test_unpushed_frame_is_written_at_once(tmp_path):
    clock = FakeClock()
    log = LatencyLog(tmp_path / "l.csv", clock=clock)
    t = timer_at(1, 100.0)
    t.durations = {"detect": 0.01}
    t.path = "CROP"
    clock.t = 100.05
    log.finish(t, pushed=False)
    log.close()
    rows = read_rows(tmp_path / "l.csv")
    assert list(rows[0]) == FIELDS
    assert rows[0]["pushed"] == "0" and rows[0]["detect_ms"] == "10.00"
    assert rows[0]["pipeline_ms"] == "50.00" and rows[0]["end_to_end_ms"] == ""


def test_pushed_frame_waits_for_render_reply(tmp_path):
    clock = FakeClock()
    log = LatencyLog(tmp_path / "l.csv", clock=clock)
    clock.t = 100.060
    log.finish(timer_at(7, 100.0), pushed=True)
    assert log.rows_written == 0          # waiting for the overlay
    clock.t = 100.085
    log.rendered(7)
    log.rendered(7)                       # duplicate reply (two overlays open) is ignored
    log.close()
    rows = read_rows(tmp_path / "l.csv")
    assert len(rows) == 1
    assert rows[0]["pipeline_ms"] == "60.00"
    assert rows[0]["push_to_render_ms"] == "25.00"
    assert rows[0]["end_to_end_ms"] == "85.00"


def test_missing_render_reply_times_out(tmp_path):
    clock = FakeClock()
    log = LatencyLog(tmp_path / "l.csv", clock=clock, render_timeout_s=2.0)
    log.finish(timer_at(1, 100.0), pushed=True)
    clock.t = 103.0                       # next frame, 3 s later: frame 1 never painted
    log.finish(timer_at(2, 102.9), pushed=False)
    log.close()
    rows = read_rows(tmp_path / "l.csv")
    assert [r["frame_id"] for r in rows] == ["1", "2"]
    assert rows[0]["end_to_end_ms"] == ""


def _load_report():
    spec = importlib.util.spec_from_file_location("latency_report", ROOT / "scripts/eval/latency_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["latency_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_report_percentiles_and_budget():
    rep = _load_report()
    assert rep.percentile([], 50) is None
    assert rep.percentile([10, 20, 30, 40], 50) == 25
    assert rep.percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    rows = [{"end_to_end_ms": str(v), "pipeline_ms": str(v - 5)} for v in (60, 80, 120)]
    s = rep.summarize(rows, budget=100)
    assert s["end_to_end_ms"]["n"] == 3
    assert s["end_to_end_ms"]["under_budget"] == pytest.approx(2 / 3)


def test_downscale_for_clip():
    cv2 = pytest.importorskip("cv2")  # noqa: F841
    from pokescanner.recognition.preprocess import downscale_for_clip
    frame = np.zeros((1772, 1017, 3), np.uint8)
    out = downscale_for_clip(frame, 224)
    assert min(out.shape[:2]) == 448 and out.shape[0] == round(1772 * 448 / 1017)
    small = np.zeros((584, 417, 3), np.uint8)   # a typical card crop: already small enough
    assert downscale_for_clip(small, 224) is small


def test_overlay_server_forwards_render_replies():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from pokescanner.overlay.server import OverlayServer
    srv = OverlayServer()
    got = []
    srv.on_rendered = got.append
    with TestClient(srv.app).websocket_connect("/ws") as ws:
        ws.send_text("ping")
        ws.send_text('{"type": "rendered", "frame_id": 42}')
        ws.send_text("{not json")
        ws.send_text('{"type": "rendered", "frame_id": 43}')
    assert got == [42, 43]
