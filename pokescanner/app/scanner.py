"""Live scanner: DXcam capture → YOLO → CLIP/FAISS → prices → overlay (`py main.py`)."""

import sys
import json
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from pokescanner.paths import PROJECT_ROOT, CONFIGS_DIR, OUTPUT_DIR
from pokescanner.pricing.slab_prices import GRADE_NAMES
from pokescanner.app.startup import _warmup_yolo, inject_card_backs, check_and_refresh_prices


def run_scanner(settings: dict, overlay_window: bool = False, overlay_flag: str | None = None,
                log_latency: bool = False):
    """
    Continuous live scanner — full-frame CLIP.
    """
    import ctypes
    import ctypes.wintypes

    print("\n  Loading all models and data into memory...")
    start_load = time.time()

    from pokescanner.recognition.clip_encoder import CLIPEncoder
    from pokescanner.recognition.faiss_search import FAISSSearch
    from pokescanner.pricing.price_db import PriceDB
    from pokescanner.detection.card_detector import CardDetector
    from pokescanner.overlay.server import OverlayServer, OverlayUpdate, OverlayCard

    clip_settings = settings.get("recognition", {})
    # Latency fast path (configs/settings.json → "latency"); see docs/PROGRESS.md 2026-12-17
    lat_cfg = settings.get("latency", {})
    SKIP_FULL_FRAME_ABOVE = float(lat_cfg.get("skip_full_frame_above", 0.70))
    OCR_MARGIN_BELOW = float(lat_cfg.get("ocr_margin_below", 0.0))
    encoder = CLIPEncoder(
        model_name=clip_settings.get("clip_model", "ViT-H-14"),
        pretrained=clip_settings.get("clip_pretrained", "laion2b_s32b_b79k"),
        fast_resize=bool(lat_cfg.get("fast_resize", True)),
    )
    print(f"    ✓ CLIP encoder loaded ({encoder.backend})")

    searcher = FAISSSearch(use_gpu=False)
    print(f"    ✓ FAISS index loaded ({searcher.n_cards:,} cards)")

    # Inject card backs into the FAISS index
    n_backs = inject_card_backs(encoder, searcher)
    if n_backs:
        print(f"    ✓ Card backs injected ({n_backs} → index now {searcher.n_cards:,})")

    price_db = PriceDB()
    print(f"    ✓ Price database loaded ({price_db.total_cards:,} cards)")

    # Load slab/graded price lookup
    from pokescanner.pricing.slab_prices import SlabPriceLookup
    slab_lookup = SlabPriceLookup()

    # Build pc_id lookup for cards with no TCGPlayer equivalent
    _pc_id_map: dict[str, int] = {}
    _manifest_path = PROJECT_ROOT / "data" / "card_manifest.json"
    if _manifest_path.exists():
        with open(_manifest_path) as _mf:
            _manifest_data = json.load(_mf)
        for _cid, _minfo in _manifest_data.items():
            if _cid.startswith("pc-") and "pc_id" in _minfo:
                _pc_id_map[_cid] = int(_minfo["pc_id"])
        print(f"    ✓ PC extras: {len(_pc_id_map):,} cards mapped for direct price lookup")

    # Auto-refresh prices if stale (>24h)
    check_and_refresh_prices(max_age_hours=24)

    # Thread pool for pre-fetching PriceCharting data on cards missing TCGCSV prices
    _pc_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="pc_fetch")

    yolo_path = PROJECT_ROOT / "models" / "card_detector.pt"
    card_detector = CardDetector(yolo_model_path=yolo_path if yolo_path.exists() else None)

    # Load slab label detector (optional — only if trained)
    slab_detector = None
    slab_yolo_path = PROJECT_ROOT / "models" / "slab_detector.pt"
    slab_trt_path  = PROJECT_ROOT / "models" / "slab_detector.engine"
    from ultralytics import YOLO as _YOLO
    if slab_trt_path.exists():
        try:
            slab_detector = _YOLO(str(slab_trt_path), task='obb')
            _warmup_yolo(slab_detector, 1024)
            print(f"    ✓ Slab detector: {slab_trt_path.name} (TRT)")
        except Exception as _e:
            print(f"    ⚠ TRT slab engine failed ({_e}) — falling back to PyTorch")
    if slab_detector is None and slab_yolo_path.exists():
        try:
            slab_detector = _YOLO(str(slab_yolo_path), task='obb')
            print(f"    ✓ Slab detector: {slab_yolo_path.name} (PyTorch)")
        except Exception as _e:
            print(f"    ⚠ Slab detector load failed: {_e}")
    if slab_detector is None:
        print(f"    - Slab detector not found (train with: py scripts/training/retrain_slab_yolo.py)")

    # Load slab label FAISS searcher (Tier-1 company identification)
    from pokescanner.recognition.slab_faiss_search import SlabFAISSSearch
    slab_embeddings_path = PROJECT_ROOT / "data" / "slab_embeddings" / "faiss_index.bin"
    slab_searcher = None
    if slab_embeddings_path.exists():
        slab_searcher = SlabFAISSSearch()
        print(f"    ✓ Slab FAISS searcher loaded ({slab_searcher.n_slabs} label embeddings)")
    else:
        print(f"    - Slab FAISS index not found (run: py scripts/index/build_slab_embeddings.py)")

    # Create OCR state early so the preload below can set slab_ocr
    import re
    class OCRState:
        reader = None
        slab_ocr = None

    ocr = OCRState()

    # Preload slab OCR so first scan has no delay
    if slab_searcher is not None:
        from pokescanner.recognition.slab_ocr import SlabOCR
        ocr.slab_ocr = SlabOCR()
        print(f"    ✓ Slab OCR loaded (EasyOCR fast-mode)")

    overlay_cfg = settings.get("overlay", {})
    overlay_port = overlay_cfg.get("websocket_port", 8765)
    overlay = OverlayServer(port=overlay_port)
    overlay.set_slab_lookup(slab_lookup)
    overlay.start()

    latency_log = None
    _lat_frame = [0]
    if log_latency:
        from pokescanner.app.latency import LatencyLog
        latency_log = LatencyLog(OUTPUT_DIR / f"latency_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        overlay.on_rendered = latency_log.rendered
        print(f"    ✓ Latency log: {latency_log.path}")

    load_time = time.time() - start_load
    print(f"\n  All systems ready in {load_time:.1f}s")

    # Screen capture
    region = None
    monitor_idx = 0
    roi_path = CONFIGS_DIR / "roi.json"
    if roi_path.exists():
        with open(roi_path) as f:
            _roi = json.load(f)
        region = tuple(_roi["region"])
        monitor_idx = _roi.get("monitor", 0)
        print(f"  Capture region: {region}")

    try:
        import dxcam
    except ImportError:
        print("\n  ✗ dxcam not installed.")
        return

    camera = None
    try:
        camera = dxcam.create(output_idx=monitor_idx, output_color="BGR")
    except Exception:
        pass

    if camera is None:
        # DXCam unavailable (Optimus/iGPU layout) — fall back to mss (GDI BitBlt)
        try:
            import mss as _mss
            import threading as _threading

            class _MssCamera:
                def __init__(self, mon_idx):
                    self._mon_idx = mon_idx
                    self._frame   = None
                    self._running = False
                    self._thread  = None

                def start(self, region=None, target_fps=30):
                    self._region  = region
                    self._running = True
                    interval = 1.0 / target_fps
                    def _loop():
                        with _mss.mss() as sct:
                            mon = sct.monitors[self._mon_idx + 1]
                            cap = ({"left": region[0], "top": region[1],
                                    "width": region[2] - region[0],
                                    "height": region[3] - region[1]}
                                   if region else mon)
                            while self._running:
                                shot = sct.grab(cap)
                                self._frame = np.array(shot)[:, :, :3]
                                time.sleep(interval)
                    self._thread = _threading.Thread(target=_loop, daemon=True)
                    self._thread.start()

                def get_latest_frame(self):
                    return self._frame

                def stop(self):
                    self._running = False
                    if self._thread:
                        self._thread.join(timeout=1.0)

            camera = _MssCamera(monitor_idx)
            print("  Capture: mss (DXCam unavailable on this GPU/display layout)")
        except ImportError:
            print("\n  ✗ DXCam unavailable and mss not installed.")
            print("    Run:  pip install mss")
            return

    # Browser focus check — uses HWND from overlay calibration, no keyword guessing
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_size_t
    user32.GetWindowRect.argtypes      = [ctypes.c_size_t, ctypes.POINTER(ctypes.wintypes.RECT)]
    user32.GetWindowRect.restype       = ctypes.c_bool

    # ROI as screen rect (left, top, right, bottom) — used for occlusion checks
    _roi_screen_rect = (region[0], region[1], region[2], region[3]) if region else None

    def _get_window_rect(hwnd):
        try:
            r = ctypes.wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(r))
            return (r.left, r.top, r.right, r.bottom)
        except Exception:
            return None

    def _rect_overlap_fraction(a, b):
        """Fraction of rect b's area covered by rect a. Both (l,t,r,bot)."""
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        b_area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / b_area

    _focus_debug_t = [0.0]

    def is_browser_focused():
        """
        True when the calibrated browser OR the overlay process window is focused.
        Falls back to keyword matching if HWND not yet received from overlay.
        """
        try:
            fg = user32.GetForegroundWindow()

            # Overlay window focused → don't pause (user is interacting with overlay UI)
            if _overlay_proc is not None:
                _pid = ctypes.c_ulong(0)
                user32.GetWindowThreadProcessId(fg, ctypes.byref(_pid))
                if _pid.value == _overlay_proc.pid:
                    return True

            stored = overlay.browser_hwnd
            now_t = time.monotonic()
            if now_t - _focus_debug_t[0] >= 15.0:
                _focus_debug_t[0] = now_t
                if stored:
                    print(f"[focus] fg={fg:#x}  stored={stored:#x}  match={fg == stored}", flush=True)
                else:
                    buf2 = ctypes.create_unicode_buffer(256)
                    user32.GetWindowTextW(fg, buf2, 256)
                    print(f"[focus] no stored hwnd yet — fg title={buf2.value!r}", flush=True)
            if stored:
                return fg == stored
            # Fallback before calibration: keyword match on title
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(fg, buf, 256)
            tl = buf.value.lower().encode()
            BROWSER_KW = [b"chrome", b"whatnot", b"brave", b"firefox", b"edge", b"opera"]
            return any(kw in tl for kw in BROWSER_KW)
        except Exception:
            return True

    def _check_occlusion():
        """
        Called when the calibrated browser is NOT focused.
        Checks whether the foreground window has been stably covering ≥40% of the
        stream ROI. Throttled to ~3 checks/sec to avoid per-frame overhead.
        Resets stability counter if window moves (still being dragged).
        """
        if _roi_screen_rect is None:
            return

        now_t = time.monotonic()
        if now_t - _occlusion_last_check[0] < 0.3:
            return
        _occlusion_last_check[0] = now_t

        try:
            fg = user32.GetForegroundWindow()
            if not fg:
                return

            # If foreground IS the calibrated browser, clear occlusion
            if fg == overlay.browser_hwnd:
                if _occlusion_paused[0]:
                    _occlusion_paused[0] = False
                    print("[scanner] occlusion cleared (calibrated browser focused)", flush=True)
                    overlay.push_patch({"type": "overlay_visibility", "visible": True})
                return

            fg_rect = _get_window_rect(fg)
            if fg_rect is None:
                return

            # Window identity or position changed — reset stability, don't commit yet
            if fg != _occlusion_hwnd[0] or fg_rect != _occlusion_rect[0]:
                _occlusion_hwnd[0]   = fg
                _occlusion_rect[0]   = fg_rect
                _occlusion_stable[0] = 0
                return

            _occlusion_stable[0] += 1
            if _occlusion_stable[0] < OCCLUSION_STABLE:
                return

            coverage = _rect_overlap_fraction(fg_rect, _roi_screen_rect)
            was = _occlusion_paused[0]
            _occlusion_paused[0] = coverage >= OCCLUSION_THRESHOLD
            if _occlusion_paused[0] != was:
                if _occlusion_paused[0]:
                    print(f"[scanner] stream covered {coverage:.0%} → pausing scan", flush=True)
                    overlay.push_patch({"type": "overlay_visibility", "visible": False})
                else:
                    print(f"[scanner] stream clear ({coverage:.0%}) → resuming scan", flush=True)
                    overlay.push_patch({"type": "overlay_visibility", "visible": True})
        except Exception:
            pass

    # Settings
    FREEZE_SECS = 5.0
    MIN_CONFIDENCE = 0.55
    SCAN_INTERVAL = 0.3
    SHIPPING_COST = 1.00       # Default shipping — adjust per streamer
    MAX_BID_MARGIN = 0.82      # 82% of (market - shipping) = your max bid
    SELLER_NAME = ""           # Current streamer name

    # Image quality gate thresholds
    BLUR_VAR_MIN = 10.0        # Laplacian variance — below this = too blurry to scan
    MOTION_MEAN_MAX = 45.0     # Inter-frame mean pixel diff — above this = card still moving
    SLAB_BLUR_VAR_MIN = 20.0   # Slab label blur gate — lenient (large grade digits dominate)

    # Accumulator settings — 3 consistent passes required before committing
    CARD_ACCUM_PASSES = 3
    SLAB_ACCUM_PASSES = 3
    SLAB_MAX_RETRIES  = 2   # low-conf vote retries before giving up and showing UNKNOWN
    CARD_ACCUM_JUMP_THRESH = 0.15
    SLAB_ACCUM_JUMP_THRESH = 0.12
    AUTO_OCR_INTERVAL = 30.0  # seconds between background seller/shipping OCR scans

    # Hotkeys: F2 = rescan, F4 = detect shipping
    from pynput import keyboard as kb
    force_rescan = False
    detect_shipping = False

    # Mutable scan counter — increment to instantly cancel all in-flight OCR/price patches
    _scan_counter = [0]
    # Previous 96×96 gray crop for inter-frame motion detection
    _prev_crop_small = [None]
    # Card IDs from the last pushed scan (for freeze early-break detection)
    _last_scan_ids = []
    # Set True by F2 to bypass the quality gate on exactly the next scan
    _force_next_scan = [False]
    # Card FAISS accumulator — 3 consistent passes before pushing overlay
    _card_accum = [None]  # None or {passes: [{matches, top_score, avg3}]}
    # Slab FAISS accumulator — 3 blur+motion-passing passes before voting on company
    _slab_accum = [None]  # None or {scan_id, n_slots, card_ids, passes: [{top3, best_score, crop}]}
    # Sequence counter: company OCR (seq=2) supersedes early generic OCR (seq=1) within a scan
    _slab_ocr_seq = [0]
    # Previous 96×96 gray slab crop for motion detection (separate from card motion baseline)
    _prev_slab_small = [None]
    # True while a card back is the top match — slab detection is meaningless then
    _showing_card_back = [False]
    # How many consecutive frames YOLO has seen a position-valid slab (gate before FAISS)
    _slab_yolo_streak = [0]
    # True after a high-confidence slab vote for the current scan — stop re-queuing accumulators
    _slab_confident = [False]
    # Timestamp of last auto-OCR background scan for seller/shipping
    _last_auto_ocr_time = [0.0]
    # Occlusion detection — another window covering Chrome
    _occlusion_paused     = [False]
    _occlusion_hwnd       = [None]  # HWND of the last checked foreground window
    _occlusion_rect       = [None]  # last known rect of that window
    _occlusion_stable     = [0]     # consecutive stable checks
    _occlusion_last_check = [0.0]   # monotonic time of last check
    OCCLUSION_STABLE      = 3       # stable checks before committing decision
    OCCLUSION_THRESHOLD   = 0.40    # 40% coverage of ROI → pause

    def _on_hotkey(key):
        nonlocal force_rescan, detect_shipping
        if key == kb.Key.f2:
            force_rescan = True
            _scan_counter[0] += 1        # invalidates all in-flight OCR/price patches
            _last_scan_ids.clear()        # bypass dedup so F2 always rescans
            _force_next_scan[0] = True    # bypass quality gate for next frame
            _prev_crop_small[0] = None    # reset card motion baseline
            _prev_slab_small[0] = None    # reset slab motion baseline
            _card_accum[0] = None         # cancel in-flight card accumulation
            _slab_accum[0] = None         # cancel in-flight slab accumulation
            # Clear the overlay immediately — don't wait for the main thread to finish OCR
            overlay.push_update(OverlayUpdate(
                matches=[], pipeline_ms=0, timestamp=time.time(),
                status="no_card", shipping_cost=SHIPPING_COST, seller_name=SELLER_NAME))
        elif key == kb.Key.f4:
            detect_shipping = True

    hotkey_listener = kb.Listener(on_press=_on_hotkey)
    hotkey_listener.daemon = True
    hotkey_listener.start()

    def _ocr_stream_info(frame):
        """OCR the stream frame to find shipping cost (bottom) and seller name (top)."""
        nonlocal SHIPPING_COST, SELLER_NAME
        try:
            if ocr.reader is None:
                import easyocr
                print(f"  [F4] Loading OCR model (first time)...")
                ocr.reader = easyocr.Reader(['en'], gpu=True, verbose=False)

            h, w = frame.shape[:2]

            # ── Bottom 25%: shipping info ──
            bottom_bar = frame[int(h * 0.75):, :]
            result_bot =ocr.reader.readtext(bottom_bar)

            if result_bot:
                texts = [item[1].lower() for item in result_bot]
                bot_text = ' '.join(texts)
                print(f"  [F4] Bottom: {bot_text}")

                # "shipping is $X.XX"
                match = re.search(r'ship\w*\s*(?:is\s*)?\$?\s*([\d]+\.?\d{0,2})', bot_text)
                if match:
                    cost = float(match.group(1))
                    if 0 < cost < 50:
                        SHIPPING_COST = cost
                        print(f"  [F4] Shipping: ${cost:.2f}")

                elif 'free' in bot_text and 'ship' in bot_text:
                    SHIPPING_COST = 0.00
                    print(f"  [F4] FREE shipping!")

                else:
                    # Fallback: any dollar amount
                    amounts = re.findall(r'\$([\d]+\.[\d]{2})', bot_text)
                    for amt in amounts:
                        cost = float(amt)
                        if 0.50 <= cost <= 15.00:
                            SHIPPING_COST = cost
                            print(f"  [F4] Probable shipping: ${cost:.2f}")
                            break
                    else:
                        print(f"  [F4] Could not find shipping")

            # ── Top 15%: seller name ──
            top_bar = frame[:int(h * 0.15), :]
            result_top = ocr.reader.readtext(top_bar)

            if result_top:
                # Filter out Whatnot UI words
                UI_WORDS = {'follow', 'following', 'live', 'share', 'report', 'viewers', 
                           'watching', 'bid', 'buy', 'sold', 'won', 'join', 'chat',
                           'send', 'gift', 'likes', 'like', 'new', 'top', 'all'}
                
                candidates = []
                for item in result_top:
                    text = item[1].strip()
                    conf = item[2] if len(item) > 2 else 0
                    text_lower = text.lower()
                    # Skip short, numeric, or UI button text
                    if (len(text) >= 3 
                        and not text.replace('.','').replace(',','').isdigit()
                        and text_lower not in UI_WORDS):
                        candidates.append((text, conf))

                if candidates:
                    # Pick highest confidence text
                    best = max(candidates, key=lambda x: x[1])
                    SELLER_NAME = best[0]
                    print(f"  [F4] Seller: {SELLER_NAME}")
                else:
                    print(f"  [F4] Could not find seller name")

        except Exception as e:
            print(f"  [F4] OCR error: {e}")

    def _auto_ocr_stream_info(frame):
        """Background periodic OCR: shipping cost only (seller name comes from tab title)."""
        nonlocal SHIPPING_COST
        try:
            if ocr.reader is None:
                import easyocr
                ocr.reader = easyocr.Reader(['en'], gpu=True, verbose=False)

            h, w = frame.shape[:2]
            changed = False

            # ── Bottom-left: shipping cost — validated by 'ship' keyword ──
            ship_region = frame[int(h * 0.70):, :int(w * 0.55)]
            result2 = ocr.reader.readtext(ship_region)
            if result2:
                texts2 = ' '.join(t for _, t, _ in result2).lower()
                if 'ship' in texts2:
                    m = re.search(r'ship\w*\s*(?:is\s*|:\s*)?\$?\s*([\d]+\.?\d{0,2})', texts2)
                    if m:
                        cost = float(m.group(1))
                        if 0 <= cost < 50 and cost != SHIPPING_COST:
                            SHIPPING_COST = cost
                            print(f"  [AUTO-OCR] Shipping: ${cost:.2f}")
                            changed = True
                    elif 'free' in texts2:
                        if SHIPPING_COST != 0.00:
                            SHIPPING_COST = 0.00
                            print(f"  [AUTO-OCR] FREE shipping!")
                            changed = True
                    else:
                        has_taxes = '+ tax' in texts2 or 'taxes' in texts2
                        for amt in re.findall(r'\$([\d]+\.[\d]{2})', texts2):
                            cost = float(amt)
                            if 0.50 <= cost <= 15.00 and has_taxes and cost != SHIPPING_COST:
                                SHIPPING_COST = cost
                                print(f"  [AUTO-OCR] Shipping (+taxes): ${cost:.2f}")
                                changed = True
                                break

            if changed:
                overlay.push_patch({"type": "stream_info",
                                    "shipping_cost": SHIPPING_COST,
                                    "seller_name": SELLER_NAME})
        except Exception as e:
            print(f"  [AUTO-OCR ERROR] {e}")

    _last_resume_seller = [""]   # seller name at the last tab-resume OCR

    def _auto_ocr_on_tab_resume(prev_seller):
        """Shipping OCR fired when returning to a valid Whatnot tab.
        Waits for the page to load, then tries up to 2 times.
        - Found price → update.
        - Not found + seller same → keep existing price.
        - Not found + seller changed → reset to $1.00.
        """
        nonlocal SHIPPING_COST

        INITIAL_DELAY = 3.0   # wait for page elements to render
        RETRY_DELAY   = 3.0   # wait before second attempt

        new_seller     = overlay.seller_name
        seller_changed = bool(new_seller) and new_seller != prev_seller

        def _try_frame(label):
            nonlocal SHIPPING_COST
            try:
                if ocr.reader is None:
                    import easyocr
                    ocr.reader = easyocr.Reader(['en'], gpu=True, verbose=False)
                frame = camera.get_latest_frame()
                if frame is None:
                    return False
                h, w = frame.shape[:2]
                ship_region = frame[int(h * 0.70):, :int(w * 0.55)]
                result = ocr.reader.readtext(ship_region)
                if not result:
                    return False
                texts = ' '.join(t for _, t, _ in result).lower()
                if 'ship' not in texts:
                    return False
                m = re.search(r'ship\w*\s*(?:is\s*|:\s*)?\$?\s*([\d]+\.?\d{0,2})', texts)
                if m:
                    cost = float(m.group(1))
                    if 0 <= cost < 50:
                        SHIPPING_COST = cost
                        print(f"  [{label}] Shipping: ${cost:.2f}")
                        return True
                if 'free' in texts:
                    SHIPPING_COST = 0.00
                    print(f"  [{label}] FREE shipping!")
                    return True
                has_taxes = '+ tax' in texts or 'taxes' in texts
                for amt in re.findall(r'\$([\d]+\.[\d]{2})', texts):
                    cost = float(amt)
                    if 0.50 <= cost <= 15.00 and has_taxes:
                        SHIPPING_COST = cost
                        print(f"  [{label}] Shipping (+taxes): ${cost:.2f}")
                        return True
            except Exception as e:
                print(f"  [TAB-RESUME ERROR] {e}")
            return False

        time.sleep(INITIAL_DELAY)
        found = _try_frame("TAB-RESUME")
        if not found:
            print(f"  [TAB-RESUME] Not found, retrying in {RETRY_DELAY:.0f}s...")
            time.sleep(RETRY_DELAY)
            found = _try_frame("TAB-RESUME retry")

        if not found:
            if seller_changed:
                SHIPPING_COST = 1.00
                print(f"  [TAB-RESUME] Seller changed, no shipping found → reset $1.00")
            else:
                print(f"  [TAB-RESUME] No shipping found, seller same → keeping ${SHIPPING_COST:.2f}")

        _last_resume_seller[0] = new_seller or prev_seller
        overlay.push_patch({"type": "stream_info",
                            "shipping_cost": SHIPPING_COST,
                            "seller_name": SELLER_NAME})

    def _ocr_card_number(crop):
        """OCR bottom-left of card crop to read card number (e.g. 136/201)."""
        try:
            if ocr.reader is None:
                import easyocr
                ocr.reader = easyocr.Reader(['en'], gpu=True, verbose=False)

            h, w = crop.shape[:2]
            # Bottom-left quadrant: bottom 25%, left 40%
            bottom_left = crop[int(h * 0.75):, :int(w * 0.40)]

            if bottom_left.shape[0] < 10 or bottom_left.shape[1] < 10:
                return None, None

            result = ocr.reader.readtext(bottom_left)
            if not result:
                return None, None

            # Collect all text
            texts = ' '.join([item[1] for item in result])

            # Look for patterns: "136/201", "136 / 201", "136/201"
            match = re.search(r'(\d{1,4})\s*/\s*(\d{1,4})', texts)
            if match:
                card_num = match.group(1).lstrip('0') or '0'
                total = match.group(2).lstrip('0') or '0'
                return card_num, total

            # Fallback: just find any number that could be a card number
            nums = re.findall(r'\b(\d{1,4})\b', texts)
            if nums:
                return nums[0].lstrip('0') or '0', None

            return None, None
        except Exception:
            return None, None

    print(f"\n  ===================================================")
    print(f"  |  LIVE SCANNING (full-frame CLIP)                  |")
    print(f"  ===================================================")
    print(f"  Overlay: http://127.0.0.1:{overlay_port}")
    print(f"  Freeze: {FREEZE_SECS}s on match")
    print(f"  F2 = force rescan | F4 = detect shipping")
    print(f"  Max bid: {MAX_BID_MARGIN*100:.0f}% of (market - ${SHIPPING_COST:.2f} shipping)")
    print(f"  Press Ctrl+C to stop\n")

    scan_count = 0
    last_match_time = 0

    def _card_ok(crop_bgr) -> bool:
        """~0.5ms quality gate: reject blurry or still-moving crops before FAISS."""
        import cv2
        small = cv2.resize(crop_bgr, (96, 96))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_VAR_MIN:
            return False
        prev = _prev_crop_small[0]
        _prev_crop_small[0] = gray
        if prev is not None and cv2.absdiff(gray, prev).mean() > MOTION_MEAN_MAX:
            return False
        return True

    def _slab_crop_ok(crop_bgr) -> bool:
        """~0.5ms blur+motion gate for slab label crops.
        Lenient threshold — large grade digits are readable even with slight blur."""
        import cv2
        h, w = crop_bgr.shape[:2]
        if w > 200:
            crop_bgr = cv2.resize(crop_bgr, (200, int(h * 200 / w)),
                                  interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < SLAB_BLUR_VAR_MIN:
            return False
        # Fixed-size square only for frame-to-frame motion comparison
        small = cv2.resize(gray, (96, 96))
        prev = _prev_slab_small[0]
        _prev_slab_small[0] = small
        if prev is not None and cv2.absdiff(small, prev).mean() > MOTION_MEAN_MAX:
            return False
        return True

    def _color_vote_factor(crop, company: str, label_type: str) -> float:
        """Fast HSV color check that validates or penalizes a FAISS label prediction.
        Returns a vote-score multiplier: 1.05 = confirmed, 0.80-0.90 = contradicted.
        Runtime: < 2ms on typical 200×30 slab crops."""
        import cv2
        if crop is None or crop.size == 0:
            return 1.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        total = crop.shape[0] * crop.shape[1]

        if company == "CGC":
            if label_type == "pristine_10":
                # CGC Pristine: black label with gold/yellow accents — H 15-38 in 0-180 scale
                gold = cv2.inRange(hsv,
                                   np.array([15, 80, 120], dtype=np.uint8),
                                   np.array([38, 255, 255], dtype=np.uint8))
                return 1.05 if float(gold.sum()) / (255.0 * total) > 0.04 else 0.80
            if label_type == "modern":
                # CGC modern: red banner — H 0-10 or 165-180
                r1 = cv2.inRange(hsv,
                                 np.array([0, 100, 80], dtype=np.uint8),
                                 np.array([10, 255, 255], dtype=np.uint8))
                r2 = cv2.inRange(hsv,
                                 np.array([165, 100, 80], dtype=np.uint8),
                                 np.array([180, 255, 255], dtype=np.uint8))
                return 1.05 if float(r1.sum() + r2.sum()) / (255.0 * total) > 0.03 else 0.90

        if company == "BGS" and label_type == "black_label_10":
            # BGS Black Label: predominantly dark pixels
            dark = float((hsv[:, :, 2] < 50).sum()) / total
            return 1.05 if dark > 0.35 else 0.85

        return 1.0

    def _slab_position_ok(sx, sy, ex, ey, card_bbox) -> bool:
        """Reject slab labels that are not roughly above and aligned with the card."""
        cx, cy, cw, ch = card_bbox
        slab_w = ex - sx
        slab_cx = (sx + ex) // 2
        card_cx = cx + cw // 2
        # Width must be 45–140% of card width
        if not (cw * 0.45 <= slab_w <= cw * 1.40):
            return False
        # Horizontal center within 40% of card width from card center
        if abs(slab_cx - card_cx) > cw * 0.40:
            return False
        # Slab bottom must be above the card or at most 15% into the top of the card
        if ey > cy + ch * 0.15:
            return False
        # Slab top must be above card top
        if sy >= cy:
            return False
        return True

    def _bg_price_warmup(tcg_pid, scan_id):
        """Warm the price cache for one card immediately, parallel to OCR.
        No overlay push — _bg_slab_ocr reads from cache once grade is known."""
        if _scan_counter[0] != scan_id:
            return
        try:
            slab_lookup.fetch_graded_prices(tcg_pid)
        except Exception:
            pass

    def _bg_slab_ocr(crop, co, lt, is_unknown, scan_id, card_ids, seq=0):
        """Background: OCR grade → push grade patch → read cached prices → push full patch.
        seq guards against a generic OCR (seq=1) overwriting a company OCR (seq=2)."""
        if _scan_counter[0] != scan_id or seq < _slab_ocr_seq[0]:
            return
        try:
            # ── Grade via OCR ──
            if lt == "pristine_10":
                grade = "10P"
            elif lt == "black_label_10":
                grade = "10B"
            else:
                if ocr.slab_ocr is None:
                    from pokescanner.recognition.slab_ocr import SlabOCR
                    ocr.slab_ocr = SlabOCR()
                txt = ocr.slab_ocr.read(crop)
                sp = slab_lookup.detect_special_grade(txt, co) if co else None
                grade = sp or slab_lookup.detect_grade(txt, company=co)
                if grade is None:
                    focused, _ = ocr.slab_ocr.read_sparse(crop)
                    if focused:
                        grade = slab_lookup.detect_grade(focused, company=co)

            if not grade or _scan_counter[0] != scan_id:
                # No grade found — show generic price table so user can still see prices
                if not grade and _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0]:
                    co_disp = co or "?"
                    for si, cid in enumerate(card_ids):
                        if _scan_counter[0] != scan_id or seq < _slab_ocr_seq[0]:
                            break
                        _pid = price_db.get_tcgplayer_pid(cid)
                        _cv = [{"name": vp.variant, "price": vp.display_price}
                               for vp in price_db.get_all_variant_prices(cid)]
                        no_grade = {"company": co_disp, "grade": "?", "grade_name": "",
                                    "label_type": None, "price": None, "price_val": None,
                                    "is_estimate": False, "all_prices": {}, "pop_count": None,
                                    "card_variants": _cv}
                        if _pid and slab_lookup.has_mapping(_pid):
                            try:
                                gp = slab_lookup.fetch_graded_prices(_pid)
                                if gp:
                                    no_grade["all_prices"] = {
                                        lbl: {"display": info["display"], "price": info.get("price", 0)}
                                        for lbl, info in gp.get("prices", {}).items()
                                        if info.get("display")
                                    }
                                    no_grade["url"] = gp.get("url", "")
                            except Exception:
                                pass
                        overlay.push_patch({"slot": si, "field": "slab_info", "value": no_grade})
                return

            gn = grade.replace("B", "").replace("P", "")
            gname = GRADE_NAMES.get(gn, "")
            if grade == "10B": gname = "Black Label"
            if grade == "10P": gname = "Pristine"
            co_disp = co or "?"

            # ── Push grade immediately (price still loading) ──
            grade_only = {
                "company": co_disp, "grade": grade, "grade_name": gname,
                "label_type": lt, "price": None, "price_val": None,
                "is_estimate": False, "all_prices": {}, "pop_count": None,
            }
            for si in range(len(card_ids)):
                if _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0]:
                    overlay.push_patch({"slot": si, "field": "slab_info", "value": grade_only})

            # ── Fetch prices (fast if warmup already cached it) ──
            for si, cid in enumerate(card_ids):
                if _scan_counter[0] != scan_id or seq < _slab_ocr_seq[0]:
                    return
                _pid = price_db.get_tcgplayer_pid(cid)
                _cv = [{"name": vp.variant, "price": vp.display_price}
                       for vp in price_db.get_all_variant_prices(cid)]
                if not _pid or not slab_lookup.has_mapping(_pid):
                    if _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0]:
                        overlay.push_patch({"slot": si, "field": "slab_info",
                                            "value": {**grade_only, "price": "N/A",
                                                      "graded_variants": []}})
                    continue
                gp = slab_lookup.fetch_graded_prices(_pid)
                if gp and gp.get("_error"):
                    if _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0]:
                        overlay.push_patch({"slot": si, "field": "slab_info",
                                            "value": {**grade_only, "price": "ERR",
                                                      "graded_variants": []}})
                    continue
                if not gp or _scan_counter[0] != scan_id:
                    if gp is None and _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0]:
                        overlay.push_patch({"slot": si, "field": "slab_info",
                                            "value": {**grade_only, "price": "N/A",
                                                      "graded_variants": []}})
                    continue
                sp2 = None
                is_est = False
                if co and not is_unknown:
                    sp2 = slab_lookup.get_price_for_grade(gp, co, grade)
                    if not sp2:
                        sp2 = slab_lookup.estimate_price_for_grade(gp, grade)
                        is_est = sp2 is not None
                else:
                    sp2 = slab_lookup.estimate_price_for_grade(gp, grade)
                    is_est = sp2 is not None
                all_graded = {
                    lbl: {"display": info["display"], "price": info.get("price", 0)}
                    for lbl, info in gp.get("prices", {}).items()
                    if info.get("display")
                }
                # PriceCharting has no generic "Grade 10" row — only brand-specific ones.
                # Derive it as the median of non-premium grade-10 prices so the overlay
                # can show both the generic aggregate and the company-specific price.
                if grade and grade.replace("B", "").replace("P", "") == "10" and "Grade 10" not in all_graded:
                    _prem10 = {"PSA 10", "CGC 10 Pristine", "BGS 10 Black"}
                    _g10_vals = sorted(
                        v["price"] for k, v in all_graded.items()
                        if k not in _prem10 and "10" in k
                        and isinstance(v.get("price"), (int, float)) and v["price"] > 0
                    )
                    if _g10_vals:
                        _mid = len(_g10_vals) // 2
                        _g10_med = (_g10_vals[_mid - 1] + _g10_vals[_mid]) / 2 \
                            if len(_g10_vals) % 2 == 0 else _g10_vals[_mid]
                        all_graded["Grade 10"] = {"display": f"${_g10_med:.2f}", "price": _g10_med}
                slab_patch = {
                    "company": co_disp, "grade": grade, "grade_name": gname,
                    "label_type": lt,
                    "price": sp2["display"] if sp2 else "N/A",
                    "price_val": sp2["price"] if sp2 else None,
                    "is_estimate": is_est,
                    "all_prices": all_graded,
                    "url": gp.get("url", ""),
                    "card_name": gp.get("card_name", ""),
                    "pop_count": None,
                    "card_variants": _cv,
                }
                if _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0]:
                    overlay.push_patch({"slot": si, "field": "slab_info", "value": slab_patch})
                # Pop fetch for slot 0 only
                if si == 0 and _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0] and co and not is_unknown:
                    pop_raw = slab_lookup._fetch_pop(gp.get("url", ""))
                    if pop_raw:
                        gp["pop"] = pop_raw
                        pop_count = slab_lookup.get_population_for_grade(gp, co, grade)
                        if pop_count is not None and _scan_counter[0] == scan_id:
                            slab_patch["pop_count"] = pop_count
                            overlay.push_patch({"slot": si, "field": "slab_info",
                                                "value": slab_patch})

                # Graded variant prices for slot 0 (PriceCharting variant PC IDs)
                if si == 0 and _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0] and not is_unknown and grade:
                    _vmap = slab_lookup.get_variants(_pid)
                    if _vmap:
                        _graded_variants = []
                        for _vkey in _vmap:
                            if _scan_counter[0] != scan_id or seq < _slab_ocr_seq[0]:
                                break
                            try:
                                _vgp = slab_lookup.fetch_graded_prices(_pid, variant=_vkey)
                                if not _vgp:
                                    continue
                                _vsp = (slab_lookup.get_price_for_grade(_vgp, co, grade)
                                        if co else None)
                                if not _vsp:
                                    _vsp = slab_lookup.estimate_price_for_grade(_vgp, grade)
                                if _vsp:
                                    _graded_variants.append({
                                        "name": _vkey.replace('_', ' ').title(),
                                        "price": _vsp["display"],
                                        "price_val": _vsp["price"],
                                    })
                            except Exception:
                                pass
                        if _graded_variants and _scan_counter[0] == scan_id and seq >= _slab_ocr_seq[0]:
                            slab_patch["graded_variants"] = _graded_variants
                            overlay.push_patch({"slot": si, "field": "slab_info",
                                                "value": slab_patch})
        except Exception as e:
            print(f"  [SLAB OCR BG ERROR] {e}")

    def _do_slab_pass(frame, detections):
        """One YOLO+position+blur+motion+FAISS top-3 pass for slab company detection.
        Accumulates results in _slab_accum. After SLAB_ACCUM_PASSES consistent passes,
        votes on winner, pushes company patch, and fires OCR+prices in background.
        A score jump between consecutive passes resets the counter (earlier pass was noisy)."""
        accum = _slab_accum[0]
        if accum is None or frame is None:
            return
        scan_id = accum['scan_id']
        if _scan_counter[0] != scan_id:
            _slab_accum[0] = None
            return
        if slab_detector is None or slab_searcher is None:
            return
        # Never look for a slab label when the card back is facing the camera
        if _showing_card_back[0]:
            return
        try:
            slab_results = slab_detector(frame, conf=0.52, verbose=False)
            slab_boxes = (slab_results[0].obb
                          if slab_results and slab_results[0].obb is not None else None)
            if slab_boxes is None or len(slab_boxes) == 0:
                _slab_yolo_streak[0] = 0
                return
            best_slab_idx = slab_boxes.conf.argmax()
            pts = slab_boxes.xyxyxyxy[best_slab_idx].cpu().numpy().astype(int)
            sx = max(0, pts[:, 0].min())
            sy = max(0, pts[:, 1].min())
            ex = min(frame.shape[1], pts[:, 0].max())
            ey = min(frame.shape[0], pts[:, 1].max())
            slab_w = ex - sx
            slab_h = ey - sy
            if slab_w <= 10 or slab_h <= 10:
                _slab_yolo_streak[0] = 0
                return
            # Aspect ratio: labels are landscape strips, never square or portrait
            if slab_w < slab_h * 1.5:
                _slab_yolo_streak[0] = 0
                return
            # Card detection required — no card means no valid slab label
            if not detections:
                _slab_yolo_streak[0] = 0
                return
            _, _, _, ch = detections[0].bbox
            # Label height must be thin relative to the card
            if slab_h > ch * 0.35:
                _slab_yolo_streak[0] = 0
                return
            if not _slab_position_ok(sx, sy, ex, ey, detections[0].bbox):
                _slab_yolo_streak[0] = 0
                return
            # Require YOLO to fire on 2 consecutive frames before trusting it
            _slab_yolo_streak[0] += 1
            if _slab_yolo_streak[0] < 2:
                return
            slab_crop = frame[sy:ey, sx:ex]
            if not _slab_crop_ok(slab_crop):
                return  # blurry/moving — skip, try next frame
            slab_emb = encoder.encode(slab_crop)
            slab_matches = slab_searcher.search(slab_emb, top_k=3)
            if not slab_matches or slab_matches[0].score < 0.45:
                return  # too low to count

            best_score = slab_matches[0].score
            passes = accum['passes']

            # Score jump AND identity change: label was moving, earlier pass is stale.
            # Score alone can oscillate 0.12+ between frames due to CLIP variance — only
            # reset when the top-1 company+label_type actually flips (semantic change).
            if passes and best_score - passes[-1]['best_score'] > SLAB_ACCUM_JUMP_THRESH:
                prev_top = passes[-1]['top3'][0]
                if (slab_matches[0].company != prev_top.company or
                        slab_matches[0].label_type != prev_top.label_type):
                    print(f"  [SLAB ACCUM] Jump {passes[-1]['best_score']:.2f}→{best_score:.2f} "
                          f"({prev_top.company}→{slab_matches[0].company}) — reset")
                    passes.clear()

            passes.append({'top3': slab_matches[:3], 'best_score': best_score, 'crop': slab_crop.copy()})
            n = len(passes)
            print(f"  [SLAB ACCUM {n}/{SLAB_ACCUM_PASSES}] "
                  f"{slab_matches[0].company} {slab_matches[0].label_type} ({best_score:.3f})")

            if n < SLAB_ACCUM_PASSES:
                return  # keep accumulating

            # ── Vote across all 3 passes ──
            vote = {}
            for p in passes:
                for sm in p['top3']:
                    if sm.score >= 0.45:
                        key = (sm.company, sm.label_type)
                        vote[key] = vote.get(key, 0.0) + sm.score

            # Apply color hint penalty/boost for visually distinctive label types
            _hint_crop = passes[-1]['crop']
            vote = {k: v * _color_vote_factor(_hint_crop, k[0], k[1]) for k, v in vote.items()}

            n_slots = accum.get('n_slots', 1)
            card_ids = accum.get('card_ids', [])
            n_retries = accum.get('retries', 0)

            def _push_unknown_state():
                """Push UNKNOWN slab + fire generic OCR (once) for price warmup.
                If early OCR (seq>=1) already ran and pushed grade+prices, leave it intact."""
                if _slab_ocr_seq[0] >= 1:
                    return  # OCR already fired — don't overwrite its grade/prices
                _unk = {"company": "?", "grade": "?", "grade_name": "",
                        "label_type": None, "price": None, "price_val": None,
                        "is_estimate": False, "all_prices": {}, "pop_count": None,
                        "graded_variants": []}
                for _si in range(n_slots):
                    if _scan_counter[0] == scan_id:
                        overlay.push_patch({"slot": _si, "field": "slab_info", "value": _unk})
                _crop = passes[-1]['crop']
                _lt = passes[-1]['top3'][0].label_type if passes[-1]['top3'] else None
                if _lt:
                    _slab_ocr_seq[0] = 1
                    _pc_executor.submit(_bg_slab_ocr, _crop, None, _lt,
                                        False, scan_id, card_ids, seq=1)

            if not vote:
                _push_unknown_state()
                _slab_accum[0] = None
                _slab_confident[0] = True
                return

            winner = max(vote, key=vote.get)
            co, lt = winner
            lbl_disp = lt.replace("_", " ").upper()

            # Winner confidence = mean of best winner score across passes
            winner_scores = []
            for p in passes:
                best_for_winner = next(
                    (sm.score for sm in p['top3'] if sm.company == co and sm.label_type == lt),
                    None
                )
                if best_for_winner is not None:
                    winner_scores.append(best_for_winner)
            winner_confidence = sum(winner_scores) / len(winner_scores) if winner_scores else 0.0
            all_top1_agree = all(
                p['top3'] and p['top3'][0].company == co and p['top3'][0].label_type == lt
                for p in passes
            )
            print(f"  [SLAB VOTE] {co} {lbl_disp} (total={vote[winner]:.3f}, conf={winner_confidence:.3f}, unanimous={all_top1_agree})")

            if winner_confidence < 0.585:
                print(f"  [SLAB VOTE] conf={winner_confidence:.3f} < 0.585 — retry {n_retries+1}/{SLAB_MAX_RETRIES}")
                if n_retries == 0:
                    # First failure: show UNKNOWN in overlay immediately, warmup prices
                    _push_unknown_state()
                if n_retries >= SLAB_MAX_RETRIES:
                    # Exhausted retries — stay UNKNOWN
                    _slab_accum[0] = None
                    _slab_confident[0] = True
                else:
                    # Reset passes for next 3-pass attempt; keep accumulator alive
                    accum['passes'] = []
                    accum['retries'] = n_retries + 1
                return

            # ── Confident vote ≥ 0.60 ──
            _slab_accum[0] = None

            # Best crop from the pass with the highest winner score
            best_crop = passes[-1]['crop']
            for p in passes:
                if p['top3'][0].company == co and p['top3'][0].label_type == lt:
                    best_crop = p['crop']
                    break

            # Push company + loading grade immediately
            co_partial = {"company": co, "grade": None, "grade_name": "",
                          "label_type": lt, "price": None, "price_val": None,
                          "is_estimate": False, "all_prices": {}, "pop_count": None,
                          "card_variants": []}
            for si in range(n_slots):
                if _scan_counter[0] == scan_id:
                    overlay.push_patch({"slot": si, "field": "slab_info", "value": co_partial})

            # Company OCR supersedes the early generic OCR (seq=1)
            _slab_confident[0] = True
            _slab_ocr_seq[0] = 2
            _pc_executor.submit(_bg_slab_ocr, best_crop, co, lt, False, scan_id, card_ids, seq=2)
            print(f"  [SLAB VOTE] *** {co} {lbl_disp} *** conf={winner_confidence:.3f} → OCR fired")

        except Exception as e:
            print(f"  [SLAB PASS ERROR] {e}")

    _detection_paused = [False]

    def _scanner_loop():
        nonlocal scan_count, last_match_time, force_rescan, detect_shipping, SHIPPING_COST, SELLER_NAME
        camera.start(region=region, target_fps=30)
        try:
            while True:
                # Fast when accumulating (card or slab), slow when idle after a stable match
                time.sleep(0.08 if (not _last_scan_ids or _slab_accum[0] is not None)
                           else SCAN_INTERVAL)

                # Exit if the overlay process has shut itself down
                if _overlay_proc is not None and _overlay_proc.poll() is not None:
                    print("\n[scanner] overlay process exited — shutting down", flush=True)
                    break

                calibrated_browser_focused = is_browser_focused()

                # Pause when Whatnot tab is hidden — only honor scan_paused when
                # the calibrated browser window itself is focused (tab switch within
                # that window). Ignore it when focus is elsewhere (other screen, etc.).
                if overlay.scan_paused and calibrated_browser_focused:
                    if not _detection_paused[0]:
                        _detection_paused[0] = True
                        print("\n[scanner] card detection paused", flush=True)
                    continue
                if _detection_paused[0]:
                    _detection_paused[0] = False
                    print("[scanner] card detection resumed", flush=True)
                    _prev_s = _last_resume_seller[0]
                    _last_resume_seller[0] = overlay.seller_name or _prev_s
                    _pc_executor.submit(_auto_ocr_on_tab_resume, _prev_s)

                if not calibrated_browser_focused:
                    # A different window has focus — check if it covers the stream ROI.
                    _check_occlusion()
                    if _occlusion_paused[0]:
                        continue  # stream blocked → pause
                    # Not covered → DXcam still captures the stream, keep scanning
                else:
                    # Calibrated browser is focused → clear any prior occlusion
                    if _occlusion_paused[0]:
                        _occlusion_paused[0] = False
                        _occlusion_stable[0] = 0
                        _occlusion_hwnd[0]   = None
                        _occlusion_rect[0]   = None
                        print("[scanner] occlusion cleared — calibrated browser refocused", flush=True)
                        overlay.push_patch({"type": "overlay_visibility", "visible": True})

                # Seller name changed without a tab-resume event (e.g. direct tab switch)
                _cur_seller = overlay.seller_name
                if _cur_seller and _cur_seller != _last_resume_seller[0]:
                    _prev_s = _last_resume_seller[0]
                    _last_resume_seller[0] = _cur_seller
                    print(f"[scanner] seller changed → {_cur_seller!r}, firing shipping OCR")
                    _pc_executor.submit(_auto_ocr_on_tab_resume, _prev_s)

                now = time.time()

                # F2 force rescan -- bypass freeze
                if force_rescan:
                    force_rescan = False
                    last_match_time = 0
                    print(f"  [F2 - force rescan]")

                # F4 detect shipping + seller - OCR current frame
                if detect_shipping:
                    detect_shipping = False
                    print(f"  [F4 - scanning stream info...]")
                    _ocr_stream_info(frame)  # noqa: F821 — pre-existing, see docs/PROGRESS.md "Known issues"
                    print(f"  Seller: {SELLER_NAME} | Shipping: ${SHIPPING_COST:.2f}")

                # Auto-OCR seller/shipping every AUTO_OCR_INTERVAL seconds
                if time.time() - _last_auto_ocr_time[0] >= AUTO_OCR_INTERVAL:
                    _last_auto_ocr_time[0] = time.time()
                    _auto_frame = camera.get_latest_frame()
                    if _auto_frame is not None:
                        _pc_executor.submit(_auto_ocr_stream_info, _auto_frame.copy())

                if now - last_match_time < FREEZE_SECS:
                    # Early break: top-1 card changed and score is convincing → new card shown
                    _cf = camera.get_latest_frame()
                    if _cf is not None:
                        _cd = card_detector.detect(_cf)
                        _be = (encoder.encode(_cd[0].cropped)
                               if _cd and _cd[0].cropped is not None
                               else encoder.encode(_cf))
                        _cm = searcher.search(_be, top_k=3)
                        if _cm:
                            _ct = _cm[0]
                            if _ct.score >= 0.65 and not _ct.card_id.startswith("BACK-"):
                                _top3_ids = {m.card_id for m in _cm[:3]
                                             if not m.card_id.startswith("BACK-")}
                                if not _top3_ids.intersection(set(_last_scan_ids)):
                                    _card_accum[0] = None  # reset for new card
                                    last_match_time = 0    # break freeze
                        # Continue (or restart) slab detection during freeze
                        if slab_detector is not None and _slab_accum[0] is None \
                                and not _slab_confident[0] and _last_scan_ids:
                            _slab_ocr_seq[0] = 0
                            _slab_accum[0] = {
                                'scan_id': _scan_counter[0],
                                'n_slots': len(_last_scan_ids),
                                'card_ids': list(_last_scan_ids),
                                'passes': [],
                            }
                        if _slab_accum[0] is not None:
                            _do_slab_pass(_cf, _cd)
                    if now - last_match_time < FREEZE_SECS:
                        continue  # still frozen

                frame = camera.get_latest_frame()
                if frame is None:
                    continue

                pipeline_start = time.perf_counter()
                _lt = None
                if latency_log is not None:
                    from pokescanner.app.latency import FrameTimer
                    _lat_frame[0] += 1
                    _lt = FrameTimer(_lat_frame[0])

                # YOLO detect — now with strict 5-55% size filter
                detections = card_detector.detect(frame)
                if _lt:
                    _lt.mark("detect")

                # No card detected → tell overlay (only on transition from showing cards)
                if not detections:
                    _card_accum[0] = None  # reset — card left frame
                    if _last_scan_ids:
                        overlay.push_update(OverlayUpdate(
                            matches=[], pipeline_ms=0, timestamp=now, status="no_card", shipping_cost=SHIPPING_COST, seller_name=SELLER_NAME))
                        _last_scan_ids.clear()
                    continue

                best_matches = None
                used = "FULL"

                # If YOLO found a card-sized detection, try crop
                _skip_quality = _force_next_scan[0]
                _force_next_scan[0] = False  # consume — always, even if no YOLO crop
                if detections and detections[0].cropped is not None:
                    if not _skip_quality and not _card_ok(detections[0].cropped):
                        continue  # blurry or card still moving — wait for a clean frame
                    if _lt:
                        _lt.skip()
                    emb_crop = encoder.encode(detections[0].cropped)
                    if _lt:
                        _lt.mark("encode_crop")
                    m_crop = searcher.search(emb_crop, top_k=5)
                    if _lt:
                        _lt.mark("search_crop")
                    if m_crop[0].score >= MIN_CONFIDENCE:
                        best_matches = m_crop
                        used = "CROP"

                # Full frame too, unless the crop is already confident: on all 41 frozen
                # validation frames the full frame never beat a crop, and it costs ~65 ms.
                if best_matches is None or best_matches[0].score < SKIP_FULL_FRAME_ABOVE:
                    if _lt:
                        _lt.skip()
                    emb_full = encoder.encode(frame)
                    if _lt:
                        _lt.mark("encode_full")
                    m_full = searcher.search(emb_full, top_k=5)
                    if _lt:
                        _lt.mark("search_full")

                    if best_matches is None or m_full[0].score > best_matches[0].score:
                        best_matches = m_full
                        used = "FULL"

                # ── OCR card number verification ──
                # If we have a crop, try to read the card number from bottom-left
                # Only on close calls (top-1 vs top-2 margin): at stream resolution it read no
                # number on any of the 41 validation frames, and it costs ~60 ms when it runs.
                _margin = (best_matches[0].score - best_matches[1].score
                           if best_matches and len(best_matches) > 1 else 1.0)
                if (detections and detections[0].cropped is not None and best_matches
                        and _margin < OCR_MARGIN_BELOW):
                    if _lt:
                        _lt.skip()
                    card_num, card_total = _ocr_card_number(detections[0].cropped)
                    if _lt:
                        _lt.mark("ocr")
                    if card_num:
                        # Check each top-5 match for number agreement
                        for i, m in enumerate(best_matches):
                            c = price_db.lookup(m.card_id)
                            if not c:
                                continue
                            lid = c.local_id.lstrip('0') or '0'
                            if lid == card_num:
                                if i > 0:
                                    # Promote this match to #1
                                    best_matches.insert(0, best_matches.pop(i))
                                    used += f"+OCR#{card_num}"
                                    print(f"  [OCR] Number {card_num} matched → promoted {c.name}")
                                else:
                                    used += f"+OCR#{card_num}"
                                break

                pipeline_ms = (time.perf_counter() - pipeline_start) * 1000

                top = best_matches[0]

                # ── Card back check ──
                if top.card_id.startswith("BACK-"):
                    _card_accum[0] = None
                    _showing_card_back[0] = True
                    _slab_yolo_streak[0] = 0
                    if _last_scan_ids:
                        overlay.push_update(OverlayUpdate(
                            matches=[], pipeline_ms=pipeline_ms, timestamp=now,
                            status="card_back", shipping_cost=SHIPPING_COST, seller_name=SELLER_NAME))
                        _last_scan_ids.clear()
                    print(f"  [{pipeline_ms:5.1f}ms] [{used}] *** CARD BACK *** — {top.score:.3f}")
                    last_match_time = time.time()
                    continue

                if top.score < MIN_CONFIDENCE:
                    _card_accum[0] = None
                    if _last_scan_ids:
                        overlay.push_update(OverlayUpdate(
                            matches=[], pipeline_ms=0, timestamp=now,
                            status="no_card", shipping_cost=SHIPPING_COST, seller_name=SELLER_NAME))
                        _last_scan_ids.clear()
                    continue

                # ── Average confidence filter: skip noisy/garbage scans ──
                top3 = best_matches[:min(3, len(best_matches))]
                avg_conf = sum(m.score for m in top3) / len(top3)
                if top.score < 0.80 and avg_conf < 0.65:
                    continue  # low confidence across the board — keep current overlay intact

                # ── Dedup: skip overlay refresh if same card is still on screen ──
                top3_ids = [m.card_id for m in best_matches[:3]
                            if not m.card_id.startswith("BACK-")]
                if top3_ids and set(top3_ids).intersection(set(_last_scan_ids)):
                    # Same card — but restart slab detection if a label just came into frame
                    if slab_detector is not None and _slab_accum[0] is None and not _slab_confident[0]:
                        _slab_ocr_seq[0] = 0
                        _slab_accum[0] = {
                            'scan_id': _scan_counter[0],
                            'n_slots': len(_last_scan_ids),
                            'card_ids': list(_last_scan_ids),
                            'passes': [],
                        }
                        _do_slab_pass(frame, detections)
                    if _lt:
                        _lt.path = used
                        latency_log.finish(_lt, pushed=False)
                    continue  # same card — don't refresh overlay

                _last_scan_ids[:] = top3_ids[:3]
                _showing_card_back[0] = False  # real card confirmed

                scan_count += 1
                _scan_counter[0] += 1
                my_scan_id = _scan_counter[0]

                # ══ STEP 1: Init slab accumulator + fire pass 1 ══
                _slab_accum[0] = None  # discard any stale accumulator from previous card
                _slab_ocr_seq[0] = 0
                _slab_confident[0] = False
                _partial_slab = None
                if slab_detector is not None:
                    _slab_accum[0] = {
                        'scan_id': my_scan_id,
                        'n_slots': 0,    # filled after building overlay_matches
                        'card_ids': [],  # filled after building overlay_matches
                        'passes': [],
                    }
                    _do_slab_pass(frame, detections)  # pass 1 — remaining passes fire during freeze
                    if _slab_accum[0] is not None and _slab_accum[0]['passes']:
                        # Slab was seen on pass 1 — show loading tag immediately
                        _partial_slab = {"company": "?", "grade": None, "grade_name": "",
                                         "label_type": None, "price": None, "price_val": None,
                                         "is_estimate": False, "all_prices": {}, "pop_count": None}

                # Build overlay matches
                ci = price_db.lookup(top.card_id)
                price = price_db.get_best_price(top.card_id)
                name = ci.name if ci else top.card_id
                set_name = ci.set_name if ci else ""
                price_str = price.display_price if price else "N/A"

                print(f"  [{pipeline_ms:5.1f}ms] [{used}] {name} ({set_name}) — {top.score:.3f} — {price_str}")
                for m in best_matches[1:3]:
                    c2 = price_db.lookup(m.card_id)
                    n2 = c2.name if c2 else m.card_id
                    s2 = c2.set_name if c2 else ""
                    print(f"           ↳ {n2} ({s2}) — {m.score:.3f}")

                overlay_matches = []
                _slot_needs_raw_price = []
                _slot_needs_pc_price  = []

                for slot_idx, m in enumerate(best_matches[:3]):
                    if m.card_id.startswith("BACK-"):
                        continue
                    c = price_db.lookup(m.card_id)
                    p = price_db.get_best_price(m.card_id)

                    if p is not None:
                        price_display = p.display_price
                        max_bid_str = None
                        if p.market_price and p.market_price > SHIPPING_COST:
                            max_bid_str = f"${(p.market_price - SHIPPING_COST) * MAX_BID_MARGIN:.2f}"
                    else:
                        _pid = price_db.get_tcgplayer_pid(m.card_id)
                        if _pid and slab_lookup.has_mapping(_pid):
                            price_display = "-"
                            _slot_needs_raw_price.append((slot_idx, _pid))
                        elif m.card_id in _pc_id_map:
                            price_display = "-"
                            _slot_needs_pc_price.append((slot_idx, _pc_id_map[m.card_id]))
                        else:
                            price_display = "N/A"
                        max_bid_str = None

                    variant_list = []
                    for vp in price_db.get_all_variant_prices(m.card_id):
                        v_max = None
                        if vp.market_price and vp.market_price > SHIPPING_COST:
                            v_max = f"${(vp.market_price - SHIPPING_COST) * MAX_BID_MARGIN:.2f}"
                        variant_list.append({"name": vp.variant, "price": vp.display_price, "max_bid": v_max})

                    _tcg_pid = price_db.get_tcgplayer_pid(m.card_id)
                    overlay_matches.append(OverlayCard(
                        card_id=m.card_id,
                        name=c.name if c else m.card_id,
                        set_name=c.set_name if c else "",
                        rarity=c.rarity if c else "",
                        confidence=m.score,
                        market_price=price_display,
                        image_url=f"/card-by-id/{m.card_id}" if c else "",
                        max_bid=max_bid_str,
                        tcgplayer_url=c.tcgplayer_url if c else "",
                        tcgplayer_pid=str(_tcg_pid) if _tcg_pid else None,
                        variants=variant_list,
                        slab_info=_partial_slab,
                    ))

                # Wire card_ids into slab accumulator now that overlay_matches is built
                if _slab_accum[0] is not None:
                    _slab_accum[0]['n_slots'] = len(overlay_matches)
                    _slab_accum[0]['card_ids'] = [m.card_id for m in overlay_matches]
                    # Pass 1 already fired — kick off early generic OCR + price warmup in parallel
                    if _slab_accum[0]['passes']:
                        _p1 = _slab_accum[0]['passes'][0]
                        _p1_lt = _p1['top3'][0].label_type if _p1['top3'] else None
                        _cids = list(_slab_accum[0]['card_ids'])
                        for _cid in _cids:
                            _pid = price_db.get_tcgplayer_pid(_cid)
                            if _pid and slab_lookup.has_mapping(_pid):
                                _pc_executor.submit(_bg_price_warmup, _pid, my_scan_id)
                        if _p1_lt and _cids:
                            _slab_ocr_seq[0] = 1  # generic OCR seq
                            _pc_executor.submit(_bg_slab_ocr, _p1['crop'], None, _p1_lt,
                                                False, my_scan_id, _cids, seq=1)

                # ══ INSTANT PUSH — cards + slab loading tag rendered immediately ══
                if _lt:
                    _lt.path = used
                    latency_log.finish(_lt, pushed=True)  # before the push, so the render reply finds it
                overlay.push_update(OverlayUpdate(
                    matches=overlay_matches,
                    pipeline_ms=pipeline_ms,
                    timestamp=now,
                    shipping_cost=SHIPPING_COST,
                    seller_name=SELLER_NAME,
                    frame_id=_lt.frame_id if _lt else 0,
                ))
                last_match_time = time.time()

                # Raw-price fetches for slots with no local price
                def _fetch_raw_patch(slot, tcg_pid, scan_id):
                    from pokescanner.pricing.slab_prices import PriceChartingError
                    if _scan_counter[0] != scan_id:
                        return
                    try:
                        raw = slab_lookup.get_ungraded_price(tcg_pid)
                        val = f"${raw['price']:.2f}" if raw else "N/A"
                    except PriceChartingError as _e:
                        val = f"Err {_e.status_code}"
                        print(f"  [RAW PATCH HTTP {_e.status_code} slot {slot}]")
                    except Exception as _e:
                        val = "Err"
                        print(f"  [RAW PATCH ERROR slot {slot}] {_e}")
                    if _scan_counter[0] == scan_id:
                        overlay.push_patch({"slot": slot, "field": "market_price", "value": val})

                for _si, _pid in _slot_needs_raw_price:
                    _pc_executor.submit(_fetch_raw_patch, _si, _pid, my_scan_id)

                def _fetch_pc_price_patch(slot, pc_id, scan_id):
                    if _scan_counter[0] != scan_id:
                        return
                    try:
                        raw = slab_lookup.fetch_pc_ungraded_price(pc_id)
                        val = f"${raw['price']:.2f}" if raw else "N/A"
                    except Exception as _e:
                        val = "N/A"
                        print(f"  [PC PRICE ERROR slot {slot}] {_e}")
                    if _scan_counter[0] == scan_id:
                        overlay.push_patch({"slot": slot, "field": "market_price", "value": val})

                for _si, _pc_id in _slot_needs_pc_price:
                    _pc_executor.submit(_fetch_pc_price_patch, _si, _pc_id, my_scan_id)

        except KeyboardInterrupt:
            pass
        finally:
            camera.stop()
            if latency_log is not None:
                latency_log.close()
                print(f"  Latency log: {latency_log.path} ({latency_log.rows_written} frames)")
            print(f"\n\n  Scanner stopped. {scan_count} cards scanned.")

    _overlay_proc = None
    if overlay_window:
        import subprocess
        try:
            import PyQt6.QtWebEngineWidgets  # noqa: F401 — pre-flight check
        except ImportError:
            print("    ✗ Qt overlay requires PyQt6 + PyQt6-WebEngine:")
            print("      pip install PyQt6 PyQt6-WebEngine")
        else:
            qt_script = str(PROJECT_ROOT / "pokescanner" / "overlay" / "qt_overlay.py")
            cmd = [sys.executable, qt_script, f"http://127.0.0.1:{overlay_port}"]
            if overlay_flag:
                cmd.append(overlay_flag)
            _overlay_proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
            print("    ✓ Qt overlay launched (transparent, always-on-top)")

    _scanner_loop()
