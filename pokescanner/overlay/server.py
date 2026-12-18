"""
PokéScanner — Overlay WebSocket Server (Phase 7.1)

Pushes card recognition results to the browser overlay via WebSocket.
The overlay frontend connects to ws://localhost:8765 and receives JSON
updates whenever a new card is detected.
"""

import json
import asyncio
import threading
from typing import Optional
from dataclasses import dataclass, asdict, field

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class OverlayCard:
    """A single card to display in the overlay."""
    card_id: str
    name: str
    set_name: str
    rarity: str
    confidence: float
    market_price: Optional[str]
    image_url: str
    variant: str = "normal"
    max_bid: Optional[str] = None
    tcgplayer_url: str = ""
    tcgplayer_pid: Optional[str] = None  # numeric TCGPlayer product ID for /pin-data/ lookups
    variants: list = field(default_factory=list)  # [{name, price, max_bid}]
    slab_info: Optional[dict] = None  # {company, grade, grade_name, price, all_prices, url}


@dataclass
class OverlayUpdate:
    """Full overlay update pushed via WebSocket."""
    matches: list  # list of OverlayCard as dicts
    pipeline_ms: float
    timestamp: float
    status: str = "match"  # "match", "no_card", "card_back"
    shipping_cost: float = 1.00
    seller_name: str = ""
    frame_id: int = 0  # > 0 asks the overlay to reply "rendered" (latency logging)


class OverlayServer:
    """
    FastAPI server that serves the overlay HTML and pushes results via WebSocket.
    Runs in a background thread so it doesn't block the main scanner loop.
    """

    def __init__(self, port: int = 8765, host: str = "127.0.0.1"):
        self.port = port
        self.host = host
        self.app = FastAPI(title="PokéScanner Overlay")
        self._connections: list[WebSocket] = []
        self._latest_update: Optional[dict] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._slab_lookup = None
        self.scan_paused: bool = False  # set True by overlay process when hidden
        self.seller_name: str = ""      # latest seller name from tab title
        self.browser_hwnd: int = 0      # HWND of the calibrated browser window
        self.on_rendered = None         # callback(frame_id) when the overlay has painted an update

        self._setup_routes()

    def set_slab_lookup(self, lookup) -> None:
        """Inject the SlabPriceLookup so /pin-data can call it."""
        self._slab_lookup = lookup

    def _setup_routes(self):
        """Configure FastAPI routes."""
        from fastapi.responses import FileResponse
        import os

        @self.app.get("/", response_class=HTMLResponse)
        async def serve_overlay():
            overlay_path = Path(__file__).resolve().parent / "static" / "overlay.html"
            if overlay_path.exists():
                return overlay_path.read_text()
            return "<html><body><h1>PokéScanner Overlay</h1><p>overlay.html not found</p></body></html>"

        @self.app.get("/card-image/{set_id}/{card_id}")
        async def serve_card_image(set_id: str, card_id: str):
            """Serve local card images for instant display."""
            card_images_dir = PROJECT_ROOT / "data" / "card_images"
            # Try common extensions
            for ext in [".png", ".jpg", ".jpeg", ".webp"]:
                path = card_images_dir / set_id / f"{card_id}{ext}"
                if path.exists():
                    return FileResponse(path)
            # Not found — return a transparent 1x1 pixel
            return HTMLResponse(status_code=404)

        # Load manifest for path lookups
        import json as _json
        _manifest = {}
        _manifest_path = PROJECT_ROOT / "data" / "card_manifest.json"
        if _manifest_path.exists():
            with open(_manifest_path) as _f:
                _manifest = _json.load(_f)

        @self.app.get("/card-by-id/{card_id:path}")
        async def serve_card_by_id(card_id: str):
            """Serve card image by card_id using manifest path."""
            info = _manifest.get(card_id, {})
            for field in ["image_path", "image_local_path"]:
                p = info.get(field, "")
                if p:
                    full = PROJECT_ROOT / p
                    if full.exists() and full.is_file():
                        return FileResponse(full)
            return HTMLResponse(status_code=404)

        @self.app.get("/slab-logo/{company}")
        async def serve_slab_logo(company: str):
            """Serve grading company logo images."""
            logo_dir = PROJECT_ROOT / "data" / "slab_logos"
            for ext in [".png", ".jpg", ".svg", ".webp"]:
                path = logo_dir / f"{company.upper()}{ext}"
                if path.exists():
                    return FileResponse(path)
            return HTMLResponse(status_code=404)

        from fastapi.responses import JSONResponse

        @self.app.get("/pin-data/{tcg_pid}")
        async def pin_data_endpoint(tcg_pid: str, grade: str = None, company: str = None):
            """
            Called by the overlay when a card is pinned.
            Returns full PriceCharting data: graded prices + raw ungraded price.
            """
            lkp = self._slab_lookup
            if lkp is None:
                return JSONResponse({"error": "no_lookup"})

            loop = asyncio.get_event_loop()

            if not lkp.has_mapping(tcg_pid):
                raw = await loop.run_in_executor(None, lkp.get_ungraded_price, tcg_pid)
                if raw:
                    return JSONResponse({"type": "raw_only", "ungraded": raw})
                return JSONResponse({"error": "no_mapping"})

            graded = await loop.run_in_executor(None, lkp.fetch_graded_prices, tcg_pid)
            if not graded:
                return JSONResponse({"error": "fetch_failed"})

            result = {
                "type": "graded",
                "card_name": graded.get("card_name", ""),
                "url": graded.get("url", ""),
                "prices": graded.get("prices", {}),
                "pop": graded.get("pop"),
            }

            if grade and company and lkp:
                specific = lkp.get_price_for_grade(graded, company, grade)
                if not specific:
                    specific = lkp.estimate_price_for_grade(graded, grade)
                if specific:
                    result["detected_price"] = specific

                pop_info = lkp.get_pop_info(graded, company, grade)
                if pop_info:
                    result["pop_info"] = pop_info

            return JSONResponse(result)

        from fastapi import Request as _Request

        @self.app.post("/overlay-visible")
        async def set_overlay_visible(request: _Request):
            body     = await request.json()
            visible  = bool(body.get("visible", True))
            streamer = body.get("streamer")
            hwnd     = body.get("hwnd", 0)
            self.scan_paused = not visible
            if streamer:
                self.seller_name = streamer
            if hwnd:
                prev = self.browser_hwnd
                self.browser_hwnd = int(hwnd)
                if prev != self.browser_hwnd:
                    print(f"[server] browser_hwnd set → {self.browser_hwnd:#x}", flush=True)
            if streamer and self._loop:
                asyncio.run_coroutine_threadsafe(
                    self._broadcast({"type": "stream_info", "seller_name": streamer}),
                    self._loop,
                )
            return {"ok": True}

        @self.app.websocket("/ws")
        async def websocket_endpoint(ws: WebSocket):
            await ws.accept()
            self._connections.append(ws)
            try:
                if self._latest_update:
                    await ws.send_json(self._latest_update)
                while True:
                    msg = await ws.receive_text()
                    if self.on_rendered and msg.startswith("{"):
                        try:
                            ack = json.loads(msg)
                            if ack.get("type") == "rendered":
                                self.on_rendered(int(ack.get("frame_id", 0)))
                        except (ValueError, TypeError):
                            pass
            except WebSocketDisconnect:
                pass
            finally:
                if ws in self._connections:
                    self._connections.remove(ws)

    def start(self):
        """Start the server in a background thread."""
        def _run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            config = uvicorn.Config(
                self.app,
                host=self.host,
                port=self.port,
                log_level="warning",
            )
            server = uvicorn.Server(config)
            self._loop.run_until_complete(server.serve())

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        print(f"  ✓ Overlay server started at http://{self.host}:{self.port}")
        print(f"    WebSocket: ws://{self.host}:{self.port}/ws")

    def push_update(self, update: OverlayUpdate):
        """Push a new result to all connected overlay clients."""
        data = {
            "matches": [asdict(m) if hasattr(m, '__dataclass_fields__') else m
                        for m in update.matches],
            "pipeline_ms": update.pipeline_ms,
            "timestamp": update.timestamp,
            "status": update.status,
            "shipping_cost": update.shipping_cost,
            "seller_name": update.seller_name,
            "frame_id": update.frame_id,
        }
        self._latest_update = data

        # Push to all connected WebSocket clients
        if self._loop and self._connections:
            asyncio.run_coroutine_threadsafe(
                self._broadcast(data),
                self._loop,
            )

    def push_patch(self, patch: dict):
        """Push an incremental field update to all connected overlay clients."""
        data = {"type": "patch", **patch}
        if self._loop and self._connections:
            asyncio.run_coroutine_threadsafe(self._broadcast(data), self._loop)

    async def _broadcast(self, data: dict):
        """Send update to all connected clients."""
        disconnected = []
        for ws in self._connections:
            try:
                await ws.send_json(data)
            except Exception:
                disconnected.append(ws)

        for ws in disconnected:
            if ws in self._connections:
                self._connections.remove(ws)

    @property
    def client_count(self) -> int:
        return len(self._connections)