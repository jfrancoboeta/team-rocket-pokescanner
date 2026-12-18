"""Per-frame latency log for the live scanner (`py main.py --log-latency`).

Every processed frame gets a row with its stage timings. A frame that changes the
overlay also waits for the overlay's "rendered" reply (sent after the browser has
painted the update), so its row carries the full capture-to-overlay time.

All times come from time.perf_counter() in the scanner process: the render reply is
timed when the server receives it, so no clock is compared across processes. The
round trip includes the WebSocket send, the browser's paint and the reply.
"""
import csv
import threading
import time
from pathlib import Path
from typing import Optional

STAGES = ("detect", "encode_crop", "search_crop", "encode_full", "search_full", "ocr")

FIELDS = (["frame_id", "wall_time", "path", "pushed"]
          + [f"{s}_ms" for s in STAGES]
          + ["pipeline_ms", "push_to_render_ms", "end_to_end_ms"])


def _ms(seconds: Optional[float]) -> str:
    return "" if seconds is None else f"{seconds * 1000:.2f}"


class FrameTimer:
    """Stage marks for one frame, relative to the moment it was grabbed."""

    def __init__(self, frame_id: int):
        self.frame_id = frame_id
        self.t_grab = time.perf_counter()
        self.durations: dict = {}
        self._last = self.t_grab
        self.path = ""

    def mark(self, stage: str) -> None:
        """Record the time since the previous mark as `stage`."""
        now = time.perf_counter()
        self.durations[stage] = now - self._last
        self._last = now

    def skip(self) -> None:
        """Restart the stage clock without recording (time spent on something untracked)."""
        self._last = time.perf_counter()


class LatencyLog:
    """Writes one CSV row per frame; overlay-changing frames wait for the render reply."""

    def __init__(self, path: Path, render_timeout_s: float = 2.0, clock=time.perf_counter):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        self._file.flush()  # keep the header even if the scanner is killed before the first row
        self._pending: dict = {}
        self._lock = threading.Lock()
        self._timeout = render_timeout_s
        self._clock = clock
        self.rows_written = 0

    def finish(self, timer: FrameTimer, pushed: bool) -> None:
        """The frame left the pipeline. pushed=True: it was sent to the overlay just now."""
        t_done = self._clock()
        row = {
            "frame_id": timer.frame_id,
            "wall_time": f"{time.time():.3f}",
            "path": timer.path,
            "pushed": int(pushed),
            "pipeline_ms": _ms(t_done - timer.t_grab),
        }
        for s in STAGES:
            row[f"{s}_ms"] = _ms(timer.durations.get(s))
        with self._lock:
            self._expire(t_done)  # older frames first, so the CSV stays in frame order
            if pushed:
                self._pending[timer.frame_id] = (row, timer.t_grab, t_done)
            else:
                self._write(row)

    def rendered(self, frame_id: int) -> None:
        """The overlay reported it painted frame_id (called from the server thread)."""
        now = self._clock()
        with self._lock:
            item = self._pending.pop(frame_id, None)
            if item is None:
                return
            row, t_grab, t_push = item
            row["push_to_render_ms"] = _ms(now - t_push)
            row["end_to_end_ms"] = _ms(now - t_grab)
            self._write(row)

    def close(self) -> None:
        with self._lock:
            self._expire(float("inf"))
            self._file.close()

    def _expire(self, now: float) -> None:
        """Write pushed rows whose render reply never came (overlay closed or hidden)."""
        for fid in [f for f, (_, _, t_push) in self._pending.items() if now - t_push > self._timeout]:
            row, _, _ = self._pending.pop(fid)
            self._write(row)

    def _write(self, row: dict) -> None:
        self._writer.writerow(row)
        self._file.flush()
        self.rows_written += 1
