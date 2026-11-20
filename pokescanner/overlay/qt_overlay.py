"""
Transparent always-on-top overlay window for PokéScanner.

Geometry strategy:
  - F11 fullscreen: detected via MonitorFromWindow + GetWindowRect comparison.
    WS_CAPTION cannot be used — Chrome runs with WS_POPUP (no WS_CAPTION) even
    in normal windowed mode, so the style-bit approach always returned True.
  - Windowed/maximized: frame rect clamped to work area, top trimmed by a
    CACHED address-bar offset measured via Chrome_RenderWidgetHostHWND once.
    Cache survives tab transitions and Chrome internal reflows.
  - Hook filtered to the MAIN browser HWND only — Chrome fires
    EVENT_OBJECT_LOCATIONCHANGE for every internal widget move (video, popups,
    animations); without the filter those events randomly recalculate geometry.
  - Foreground hook does NOTHING for geometry — focusing any other app fires it
    with that app's HWND, previously causing the overlay to resize to that window.

Click-to-calibrate (--overlay-chrome / --overlay-edge / etc.):
  - On startup, shows a full-screen prompt asking the user to click on the stream.
  - A WH_MOUSE_LL hook captures the click position without blocking it.
  - WindowFromPoint + GetAncestor finds the exact top-level browser HWND clicked.
  - Overlay then attaches to that specific window.

Blur note:
  - CSS backdrop-filter only blurs the WebEngine's own content, NOT pixels from
    other applications. Panels use a high-opacity dark background instead.
"""

import sys
import re
import signal
import ctypes
import ctypes.wintypes

# Matches "StreamerName is live" at the start of a Whatnot tab title
_LIVE_TITLE_RE = re.compile(r'^(.+?)\s+is\s+live', re.IGNORECASE)

from PyQt6.QtWidgets import QApplication, QMainWindow
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWebEngineCore import QWebEngineSettings, QWebEnginePage
from PyQt6.QtCore import Qt, QUrl, QTimer, QRect
from PyQt6.QtGui import QColor, QWindow, QCursor, QDesktopServices

# ── Win32 constants ────────────────────────────────────────────────────────────
_GWL_EXSTYLE                 = -20
_WS_EX_LAYERED               = 0x00080000
_WS_EX_TRANSPARENT           = 0x00000020
_EVENT_OBJECT_LOCATIONCHANGE = 0x800B
_EVENT_SYSTEM_FOREGROUND     = 0x0003
_WINEVENT_OUTOFCONTEXT       = 0x0000
_WINEVENT_SKIPOWNPROCESS     = 0x0002
_GA_ROOT                     = 2
_MONITOR_DEFAULTTONEAREST    = 2

_BROWSER_CLASSES = {'Chrome_WidgetWin_1', 'MozillaWindowClass'}

_CONTENT_WIDGET_CLASSES = frozenset({
    'Chrome_RenderWidgetHostHWND',   # Chrome / Edge / Brave / Opera
    'MozillaCompositorWindowClass',  # Firefox
})

_WNDENUMPROC  = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_long)
_WinEventProc = ctypes.WINFUNCTYPE(
    None,
    ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD, ctypes.wintypes.HWND,
    ctypes.wintypes.LONG,   ctypes.wintypes.LONG,  ctypes.wintypes.DWORD,
    ctypes.wintypes.DWORD,
)


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ('cbSize',    ctypes.wintypes.DWORD),
        ('rcMonitor', ctypes.wintypes.RECT),
        ('rcWork',    ctypes.wintypes.RECT),
        ('dwFlags',   ctypes.wintypes.DWORD),
    ]


# ── Win32 helpers ──────────────────────────────────────────────────────────────

def _set_click_through(hwnd: int, on: bool) -> None:
    u32 = ctypes.windll.user32
    style = u32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
    style |= _WS_EX_LAYERED
    style = (style | _WS_EX_TRANSPARENT) if on else (style & ~_WS_EX_TRANSPARENT)
    u32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style)


def _find_whatnot_live_hwnd(classes: frozenset[str] = _BROWSER_CLASSES,
                            exes: frozenset[str] | None = None) -> int | None:
    """
    Find the best Chrome window for the overlay, in priority order:
      1. Window whose active tab is a Whatnot live stream ("X is live")
      2. Window that has any Whatnot tab open (user may be browsing for a stream)
      3. None — safe to exit

    Within each tier the foreground window is preferred (handles tab tear-out).
    """
    live: list[int] = []    # active tab is a Whatnot live stream
    any_wn: list[int] = []  # active tab is any Whatnot page

    def _cb(hwnd, _):
        u32 = ctypes.windll.user32
        # Include minimized windows — they still carry a valid active-tab title.
        # Only skip truly invisible/hidden windows (no WS_VISIBLE flag at all).
        if not u32.IsWindowVisible(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(256)
        u32.GetClassNameW(hwnd, cls, 256)
        if cls.value not in classes:
            return True
        if exes is not None and _get_process_name(hwnd) not in exes:
            return True
        title = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(hwnd, title, 512)
        tl = title.value.lower()
        if 'whatnot' in tl and 'is live' in tl:
            live.append(hwnd)
        elif 'whatnot' in tl:
            any_wn.append(hwnd)
        return True

    proc = _WNDENUMPROC(_cb)
    ctypes.windll.user32.EnumWindows(proc, 0)

    fg = ctypes.windll.user32.GetForegroundWindow()

    # Priority: live stream first, then any Whatnot tab.
    # Within each tier prefer the foreground window (handles tab tear-out).
    for pool in (live, any_wn):
        if not pool:
            continue
        # For reattach, prefer non-minimized windows as the active target
        non_min = [h for h in pool
                   if not ctypes.windll.user32.IsIconic(h)]
        candidates = non_min or pool
        return fg if fg in candidates else candidates[0]

    return None


def _find_browser_hwnd(classes: frozenset[str] = _BROWSER_CLASSES,
                       exes: frozenset[str] | None = None) -> int | None:
    found: list[int] = []

    def _cb(hwnd, _):
        u32 = ctypes.windll.user32
        if not u32.IsWindowVisible(hwnd) or u32.IsIconic(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(256)
        u32.GetClassNameW(hwnd, cls, 256)
        if cls.value not in classes:
            return True
        if exes is not None and _get_process_name(hwnd) not in exes:
            return True
        title = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(hwnd, title, 512)
        if title.value.strip():
            found.append(hwnd)
        return True

    proc = _WNDENUMPROC(_cb)
    ctypes.windll.user32.EnumWindows(proc, 0)
    return found[0] if found else None


def _browser_pid(hwnd: int) -> int:
    pid = ctypes.wintypes.DWORD(0)
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _get_process_name(hwnd: int) -> str:
    """Return the lowercase exe filename (e.g. 'chrome.exe') for the window's process."""
    pid = ctypes.wintypes.DWORD(0)
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    hproc = ctypes.windll.kernel32.OpenProcess(
        PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not hproc:
        return ""
    buf  = ctypes.create_unicode_buffer(1024)
    size = ctypes.wintypes.DWORD(1024)
    ctypes.windll.kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size))
    ctypes.windll.kernel32.CloseHandle(hproc)
    return buf.value.rsplit('\\', 1)[-1].lower() if buf.value else ""


def _is_f11_fullscreen(hwnd: int) -> bool:
    """
    True only when the browser is F11-fullscreen (window covers the monitor exactly).
    WS_CAPTION cannot be used: Chrome runs with WS_POPUP even in windowed mode,
    so (style & WS_CAPTION) == 0 is always True for Chrome — never use it.
    IsZoomed catches maximized (which is not fullscreen).
    """
    u32 = ctypes.windll.user32
    if u32.IsZoomed(hwnd):
        return False
    wr = ctypes.wintypes.RECT()
    if not u32.GetWindowRect(hwnd, ctypes.byref(wr)):
        return False
    hmon = u32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
    if not hmon:
        return False
    mi = _MONITORINFO()
    mi.cbSize = ctypes.sizeof(_MONITORINFO)
    ctypes.windll.user32.GetMonitorInfoW(hmon, ctypes.byref(mi))
    mr = mi.rcMonitor
    return (abs(wr.left - mr.left) <= 2 and abs(wr.top - mr.top) <= 2 and
            abs(wr.right - mr.right) <= 2 and abs(wr.bottom - mr.bottom) <= 2)


def _hwnd_logical_rect(hwnd: int) -> QRect | None:
    try:
        qwin = QWindow.fromWinId(hwnd)
        if qwin:
            return qwin.frameGeometry()
    except Exception:
        pass
    return None


def _measure_addr_bar_px(browser_hwnd: int) -> int | None:
    """
    Distance in logical px from frame top to content-widget top (address-bar height).
    Returns None if the content widget isn't ready yet.
    """
    u32 = ctypes.windll.user32
    fr = ctypes.wintypes.RECT()
    if not u32.GetWindowRect(browser_hwnd, ctypes.byref(fr)):
        return None
    margin = 20

    best_area  = 0
    best_top_p = None

    def _cb(hwnd, _):
        nonlocal best_area, best_top_p
        cls = ctypes.create_unicode_buffer(64)
        u32.GetClassNameW(hwnd, cls, 64)
        if cls.value in _CONTENT_WIDGET_CLASSES:
            r = ctypes.wintypes.RECT()
            if u32.GetWindowRect(hwnd, ctypes.byref(r)):
                if (r.left < fr.left - margin or r.top < fr.top - margin or
                        r.right > fr.right + margin or r.bottom > fr.bottom + margin):
                    return True
                area = max(0, r.right - r.left) * max(0, r.bottom - r.top)
                if area > best_area:
                    best_area  = area
                    best_top_p = r.top
        return True

    proc = _WNDENUMPROC(_cb)
    u32.EnumChildWindows(browser_hwnd, proc, 0)

    if best_top_p is None or best_area < 10000:
        return None
    dpr = QApplication.primaryScreen().devicePixelRatio()
    offset = round(best_top_p / dpr) - round(fr.top / dpr)
    return offset if offset > 5 else None


# ── WebEngine page classes ─────────────────────────────────────────────────────

class _PopupPage(QWebEnginePage):
    def __init__(self, profile):
        super().__init__(profile)
        self.urlChanged.connect(self._open)

    def _open(self, url):
        if url.isValid() and url.scheme() in ('http', 'https'):
            QDesktopServices.openUrl(url)
        self.deleteLater()


class _OverlayPage(QWebEnginePage):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._popup: '_PopupPage | None' = None   # keep alive until Qt is done

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):
        if url.scheme() == 'pokescanner':
            if url.host() == 'exit':
                import os
                from PyQt6.QtWidgets import QApplication
                QApplication.instance().quit()
                try:
                    os.kill(os.getppid(), signal.CTRL_C_EVENT)
                except Exception:
                    os.kill(os.getppid(), signal.SIGTERM)
            return False
        if (url.scheme() in ('http', 'https') and
                url.host() not in ('127.0.0.1', 'localhost')):
            QDesktopServices.openUrl(url)
            return False
        return super().acceptNavigationRequest(url, nav_type, is_main_frame)

    def createWindow(self, win_type):
        self._popup = _PopupPage(self.profile())
        return self._popup


# Calibration overlay HTML injected into the page while waiting for user click
_CALIB_JS_SHOW = """
(function(){
  var d = document.getElementById('_calib');
  if (!d) {
    d = document.createElement('div');
    d.id = '_calib';
    d.style.cssText = [
      'position:fixed','top:0','left:0','right:0','bottom:0',
      'background:rgba(0,0,0,0.75)','z-index:99999',
      'display:flex','flex-direction:column',
      'align-items:center','justify-content:center',
      'font-family:system-ui,sans-serif','color:#fff','pointer-events:none'
    ].join(';');
    d.innerHTML = '<div style="font-size:22px;font-weight:700;margin-bottom:12px">&#127919; Overlay Calibration</div>'
      + '<div style="font-size:15px;opacity:0.85;text-align:center;max-width:500px">Click anywhere on the browser window<br>you want the overlay to attach to.</div>'
      + '<button id="_calib_exit" onclick="window.location=\\'pokescanner://exit\\'"'
      + ' style="position:fixed;bottom:40px;right:40px;background:#dc2626;color:#fff;'
      + 'border:none;border-radius:8px;padding:12px 28px;font-size:16px;font-weight:700;'
      + 'cursor:pointer;pointer-events:auto;letter-spacing:0.5px;box-shadow:0 4px 12px rgba(0,0,0,0.5)">'
      + 'EXIT CALIBRATION</button>';
    document.body.appendChild(d);
  }
})();
"""
_CALIB_JS_HIDE = """
(function(){ var d=document.getElementById('_calib'); if(d) d.remove(); })();
"""


# ── Overlay window ─────────────────────────────────────────────────────────────

class OverlayWindow(QMainWindow):
    def __init__(self, url: str, calibrate: bool = False,
                 allowed_classes: frozenset[str] | None = None,
                 allowed_exes: frozenset[str] | None = None):
        super().__init__()
        self._click_through        = True
        self._browser_hwnd         = None
        self._browser_pid          = None
        self._last_target: QRect | None = None
        self._hook_proc            = None
        self._hook_fg_proc         = None
        self._hooks: list          = []
        self._addr_bar_px: int | None = None
        self._calibrating          = calibrate
        self._calibrated_manually  = False   # locked to the exact HWND the user clicked
        self._shutting_down        = False
        self._reattach_attempts    = 0       # retries after calibrated window closes
        self._calib_timer: QTimer | None = None
        # When set, only HWNDs of these classes/exes are accepted
        self._allowed_classes  = allowed_classes or _BROWSER_CLASSES
        self._allowed_exes     = allowed_exes  # None = any exe
        self._hidden_minimized  = False
        self._hidden_wrong_tab  = False   # True when active tab is not a Whatnot live stream
        self._last_streamer: str | None = None
        self._rest_base         = url.rstrip('/')

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

        self._view = QWebEngineView(self)
        self._view.setStyleSheet("background: transparent;")

        page = _OverlayPage(self._view)
        page.setBackgroundColor(QColor(0, 0, 0, 0))
        page.settings().setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        page.settings().setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        self._view.setPage(page)

        self._view.load(QUrl(url))
        self.setCentralWidget(self._view)

        self.setGeometry(QApplication.primaryScreen().geometry())
        self.show()
        QTimer.singleShot(200, lambda: _set_click_through(int(self.winId()), True))

        self._geo_debounce = QTimer(self)
        self._geo_debounce.setSingleShot(True)
        self._geo_debounce.timeout.connect(self._apply_geometry)

        if calibrate:
            # Show calibration prompt after page loads; don't auto-discover browser
            self._view.loadFinished.connect(self._on_load_for_calibration)
        else:
            hwnd = _find_browser_hwnd(self._allowed_classes, self._allowed_exes)
            self._browser_hwnd = hwnd
            self._browser_pid  = _browser_pid(hwnd) if hwnd else None
            self._apply_geometry()
            self._install_hooks()
            for delay_ms in (400, 800, 1500, 3000):
                QTimer.singleShot(delay_ms, self._apply_geometry)

        self._poll = QTimer(self)
        self._poll.setInterval(1000)
        self._poll.timeout.connect(self._check_browser_changed)
        self._poll.start()

        self._hover_timer = QTimer(self)
        self._hover_timer.setInterval(50)
        self._hover_timer.timeout.connect(self._poll_hover)
        QTimer.singleShot(800, self._hover_timer.start)

    # ── Calibration ────────────────────────────────────────────────────────────

    def _on_load_for_calibration(self, ok: bool) -> None:
        self._view.loadFinished.disconnect(self._on_load_for_calibration)
        QTimer.singleShot(300, self._start_calibration)

    def _start_calibration(self) -> None:
        """Show the calibration prompt and wait for the user to interact with a browser window."""
        self._view.page().runJavaScript(_CALIB_JS_SHOW)
        self.setGeometry(QApplication.primaryScreen().geometry())

        u32 = ctypes.windll.user32
        fg_now = u32.GetForegroundWindow()
        cls_buf = ctypes.create_unicode_buffer(256)
        u32.GetClassNameW(fg_now, cls_buf, 256)
        # Chrome window already in focus at calibration start — skip it until the user
        # does something (click inside it, or focus away and come back).
        self._calib_initial_fg     = fg_now if cls_buf.value in self._allowed_classes else None
        self._calib_focus_changed  = False   # True once fg moves away from _calib_initial_fg
        self._calib_mouse_hook     = None

        # Low-level mouse hook: accept on any left-click inside a Chrome window.
        # WPARAM and LPARAM are pointer-sized on 64-bit Windows — must use c_size_t,
        # not wintypes.LPARAM (c_long = 32-bit), to avoid overflow in CallNextHookEx.
        WH_MOUSE_LL    = 14
        WM_LBUTTONDOWN = 0x0201
        _HookProc = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_int,
                                       ctypes.c_size_t, ctypes.c_size_t)

        # Set matching argtypes so ctypes doesn't truncate the 64-bit lParam
        u32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                       ctypes.c_size_t, ctypes.c_size_t]
        u32.CallNextHookEx.restype  = ctypes.c_long

        def _mouse_proc(nCode, wParam, lParam):
            if nCode >= 0 and wParam == WM_LBUTTONDOWN and self._calibrating:
                try:
                    pt = ctypes.wintypes.POINT()
                    u32.GetCursorPos(ctypes.byref(pt))
                    child = u32.WindowFromPoint(pt)
                    root  = u32.GetAncestor(child, _GA_ROOT)
                    if root:
                        cb = ctypes.create_unicode_buffer(256)
                        u32.GetClassNameW(root, cb, 256)
                        if cb.value in self._allowed_classes:
                            if self._allowed_exes is None or _get_process_name(root) in self._allowed_exes:
                                tb = ctypes.create_unicode_buffer(512)
                                u32.GetWindowTextW(root, tb, 512)
                                if tb.value.strip():
                                    QTimer.singleShot(0, lambda h=root: self._accept_calibration(h))
                except Exception:
                    pass
            return u32.CallNextHookEx(None, nCode, wParam, lParam)

        self._calib_hook_proc  = _HookProc(_mouse_proc)
        self._calib_mouse_hook = u32.SetWindowsHookExW(
            WH_MOUSE_LL, self._calib_hook_proc, None, 0)

        if self._calib_timer is None:
            self._calib_timer = QTimer(self)
            self._calib_timer.setInterval(150)
            self._calib_timer.timeout.connect(self._check_calibration_foreground)
        self._calib_timer.start()

    def _accept_calibration(self, fg: int) -> None:
        """Lock overlay to the given browser HWND and optionally redirect to the Whatnot window."""
        if not self._calibrating:
            return  # already accepted (click + focus race)
        u32  = ctypes.windll.user32
        cls  = ctypes.create_unicode_buffer(256)
        u32.GetClassNameW(fg, cls, 256)
        exe  = _get_process_name(fg)

        if self._calib_timer:
            self._calib_timer.stop()
        if getattr(self, '_calib_mouse_hook', None):
            u32.UnhookWindowsHookEx(self._calib_mouse_hook)
            self._calib_mouse_hook = None
        self._browser_hwnd        = fg
        self._browser_pid         = _browser_pid(fg)
        self._addr_bar_px         = None
        self._calibrating         = False
        self._calibrated_manually = True
        self._reattach_attempts   = 0
        self._apply_geometry()
        self._install_hooks()
        for delay_ms in (400, 800, 1500):
            QTimer.singleShot(delay_ms, self._apply_geometry)
        self._view.page().runJavaScript(_CALIB_JS_HIDE)
        print(f"[qt_overlay] calibrated → HWND {fg:#x} ({cls.value} / {exe})", flush=True)

        # If the selected window has no Whatnot live tab, look for one that does.
        buf = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(fg, buf, 512)
        tl = buf.value.lower()
        if not ('whatnot' in tl and 'is live' in tl):
            other = _find_whatnot_live_hwnd(self._allowed_classes, self._allowed_exes)
            if other and other != fg:
                print(f"[qt_overlay] selected window has no live tab — redirecting to {other:#x}", flush=True)
                self._browser_hwnd = other
                self._browser_pid  = _browser_pid(other)
                self._addr_bar_px  = None
                self._apply_geometry()
                self._install_hooks()

        self._notify_scan_state(True)
        print(f"[qt_overlay] notified scanner: hwnd={self._browser_hwnd:#x}", flush=True)

    def _check_calibration_foreground(self) -> None:
        u32 = ctypes.windll.user32
        fg  = u32.GetForegroundWindow()
        if not fg:
            return

        # Track whether focus has ever moved away from the initial Chrome window.
        if fg != self._calib_initial_fg:
            self._calib_focus_changed = True

        # The initial Chrome window is accepted only after focus has moved elsewhere
        # and come back (user deliberately re-focused it).  A different Chrome window
        # is accepted the first time it becomes foreground.
        if fg == self._calib_initial_fg and not self._calib_focus_changed:
            return

        cls = ctypes.create_unicode_buffer(256)
        u32.GetClassNameW(fg, cls, 256)
        if cls.value not in self._allowed_classes:
            return
        if self._allowed_exes is not None:
            if _get_process_name(fg) not in self._allowed_exes:
                return
        title = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(fg, title, 512)
        if not title.value.strip():
            return

        self._accept_calibration(fg)

    # ── Browser tracking ───────────────────────────────────────────────────────

    def _check_browser_changed(self) -> None:
        if self._calibrating:
            return

        # When user clicked to calibrate, we're locked to that exact HWND.
        # Never auto-discover a different browser window — that would break focus/
        # occlusion detection by silently replacing the calibrated HWND.
        if self._calibrated_manually:
            hwnd = self._browser_hwnd
            if hwnd and not ctypes.windll.user32.IsWindow(hwnd):
                # Window just closed — Chrome may still be transitioning (tab tear-out
                # creates a short-lived intermediary window before settling).
                # Clear the hwnd and let the retry loop find the final window.
                print(f"[qt_overlay] calibrated window {hwnd:#x} closed — waiting for Chrome to settle…", flush=True)
                self._browser_hwnd     = None
                self._reattach_attempts = 1

            if self._browser_hwnd is None and self._reattach_attempts > 0:
                if self._reattach_attempts < 2:
                    # Skip first tick — Chrome's intermediary window may still be alive
                    self._reattach_attempts += 1
                    return
                new_hwnd = _find_whatnot_live_hwnd(self._allowed_classes, self._allowed_exes)
                if new_hwnd:
                    print(f"[qt_overlay] reattaching to {new_hwnd:#x} (attempt {self._reattach_attempts})", flush=True)
                    self._browser_hwnd      = new_hwnd
                    self._browser_pid       = _browser_pid(new_hwnd)
                    self._addr_bar_px       = None
                    self._reattach_attempts = 0
                    self._apply_geometry()
                    self._install_hooks()
                    self._notify_scan_state(True)
                    for delay_ms in (200, 500, 1000):
                        QTimer.singleShot(delay_ms, self._apply_geometry)
                else:
                    # No active Whatnot tab visible right now — but Chrome may still be
                    # open with Whatnot in a background tab.  Only exit when Chrome itself
                    # is completely gone (no windows of the calibrated browser remain).
                    any_chrome = _find_browser_hwnd(self._allowed_classes, self._allowed_exes)
                    if any_chrome:
                        # Chrome alive — keep polling, don't exit
                        self._reattach_attempts = 2  # stay at threshold, search every tick
                    else:
                        print("[qt_overlay] Chrome closed entirely — exiting", flush=True)
                        self._shutdown()
                        return

            self._check_tab_title()
            return

        hwnd = _find_browser_hwnd(self._allowed_classes, self._allowed_exes)
        if hwnd is None and self._browser_hwnd is not None:
            if ctypes.windll.user32.IsWindow(self._browser_hwnd):
                hwnd = self._browser_hwnd  # keep existing if still valid
        if hwnd != self._browser_hwnd:
            self._browser_hwnd = hwnd
            self._browser_pid  = _browser_pid(hwnd) if hwnd else None
            self._addr_bar_px  = None
            self._apply_geometry()
            self._install_hooks()

        self._check_tab_title()

    def _check_tab_title(self) -> None:
        """Hide overlay + pause detection when not on a Whatnot live tab.
        Also extracts and pushes the streamer name whenever it changes."""
        hwnd = self._browser_hwnd
        if not hwnd or not ctypes.windll.user32.IsWindow(hwnd):
            return
        buf = ctypes.create_unicode_buffer(512)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, 512)
        title = buf.value
        tl    = title.lower()

        is_live = 'whatnot' in tl and 'is live' in tl
        streamer: str | None = None
        if is_live:
            m = _LIVE_TITLE_RE.search(title)
            streamer = m.group(1).strip() if m else None

        # Push streamer name whenever it changes (even between two live tabs)
        if streamer and streamer != self._last_streamer:
            self._last_streamer = streamer
            print(f"[overlay] Whatnot live: {streamer}", flush=True)
            self._notify_scan_state(True, streamer=streamer)
        elif not is_live and self._last_streamer:
            self._last_streamer = None

        if not is_live and self._calibrated_manually and self._reattach_attempts == 0:
            # Active tab on the calibrated window is no longer Whatnot.
            # Two possible causes:
            #   a) User moved/tore the Whatnot tab out → another Chrome window now has it
            #   b) User simply clicked a different tab (TCGPlayer, etc.) — Whatnot is still
            #      open in the background and we must NOT trigger a reattach or exit.
            #
            # We check right now: if another Chrome window already shows Whatnot as its
            # active tab, the tab was moved → start the delayed reattach.
            # Otherwise stay put — user is just browsing another tab.
            other = _find_whatnot_live_hwnd(self._allowed_classes, self._allowed_exes)
            if other and other != self._browser_hwnd:
                print("[qt_overlay] Whatnot tab moved to another window — waiting for Chrome to settle…", flush=True)
                self._browser_hwnd      = None
                self._reattach_attempts = 1

        prev = self._hidden_wrong_tab
        self._hidden_wrong_tab = not is_live
        if prev != self._hidden_wrong_tab:
            if self._hidden_wrong_tab:
                print("[overlay] not a Whatnot live tab — pausing detection", flush=True)
            self._sync_visible()

    def _install_hooks(self) -> None:
        u32 = ctypes.windll.user32
        for h in self._hooks:
            u32.UnhookWinEvent(h)
        self._hooks.clear()

        browser_hwnd = self._browser_hwnd

        def _loc_cb(hHook, event, hwnd, idObject, idChild, dwThread, dwTime):
            # Only fire when the MAIN browser window itself moves/resizes.
            try:
                if hwnd == browser_hwnd:
                    self._geo_debounce.start(60)
            except Exception:
                pass

        def _fg_cb(hHook, event, hwnd, idObject, idChild, dwThread, dwTime):
            # Foreground changes must NOT touch geometry — focusing any app fires
            # this with that app's HWND. Re-discovery is handled by the 1 s poll.
            pass

        self._hook_proc    = _WinEventProc(_loc_cb)
        self._hook_fg_proc = _WinEventProc(_fg_cb)
        pid = self._browser_pid or 0

        if pid:
            h = u32.SetWinEventHook(
                _EVENT_OBJECT_LOCATIONCHANGE, _EVENT_OBJECT_LOCATIONCHANGE,
                None, self._hook_proc, pid, 0, _WINEVENT_OUTOFCONTEXT,
            )
            if h:
                self._hooks.append(h)

        h = u32.SetWinEventHook(
            _EVENT_SYSTEM_FOREGROUND, _EVENT_SYSTEM_FOREGROUND,
            None, self._hook_fg_proc, 0, 0,
            _WINEVENT_OUTOFCONTEXT | _WINEVENT_SKIPOWNPROCESS,
        )
        if h:
            self._hooks.append(h)

    # ── Geometry ───────────────────────────────────────────────────────────────

    def _shutdown(self) -> None:
        """Stop all timers and exit the process cleanly."""
        if self._shutting_down:
            return
        self._shutting_down = True
        for t in [self._poll, self._hover_timer,
                  getattr(self, '_calib_timer', None),
                  getattr(self, '_geo_debounce', None)]:
            if t is not None:
                t.stop()
        QApplication.quit()
        # Belt-and-suspenders: if the event loop doesn't exit within 1 s, force it.
        import threading
        def _force_exit():
            import time, os
            time.sleep(1.0)
            os._exit(0)
        threading.Thread(target=_force_exit, daemon=True).start()

    def _sync_visible(self) -> None:
        """Show or hide the overlay based on all hide flags; notify the scanner."""
        want = not self._hidden_minimized and not self._hidden_wrong_tab and not self._calibrating
        if want and not self.isVisible():
            self.show()
            self._notify_scan_state(True)
        elif not want and self.isVisible():
            self.hide()
            self._notify_scan_state(False)

    def _notify_scan_state(self, visible: bool, streamer: str | None = None) -> None:
        """POST overlay visibility (and optional streamer name) to the scanner server."""
        import threading, urllib.request, json as _json
        url  = self._rest_base + '/overlay-visible'
        data = {'visible': visible}
        if streamer:
            data['streamer'] = streamer
        if self._browser_hwnd:
            data['hwnd'] = self._browser_hwnd
        body = _json.dumps(data).encode()

        def _post():
            try:
                req = urllib.request.Request(
                    url, data=body,
                    headers={'Content-Type': 'application/json'},
                    method='POST')
                urllib.request.urlopen(req, timeout=2)
            except Exception:
                pass

        threading.Thread(target=_post, daemon=True).start()

    def _screen_for_hwnd(self, hwnd: int | None):
        """Return the Qt screen that contains the centre of the given HWND, or primary."""
        if hwnd:
            frame = _hwnd_logical_rect(hwnd)
            if frame is not None:
                s = QApplication.screenAt(frame.center())
                if s is not None:
                    return s
        return QApplication.primaryScreen()

    def _apply_geometry(self) -> None:
        if self._calibrating:
            return
        try:
            hwnd = self._browser_hwnd
            if hwnd is not None and not ctypes.windll.user32.IsWindow(hwnd):
                hwnd = None
                self._browser_hwnd = None
                self._browser_pid  = None
                self._addr_bar_px  = None

            screen    = self._screen_for_hwnd(hwnd)
            full      = screen.geometry()
            available = screen.availableGeometry()

            # ── Minimized check ────────────────────────────────────────────────
            if hwnd is not None and ctypes.windll.user32.IsIconic(hwnd):
                if not self._hidden_minimized:
                    self._hidden_minimized = True
                    self._sync_visible()
                return
            if self._hidden_minimized:
                self._hidden_minimized = False
                self._sync_visible()
            # ──────────────────────────────────────────────────────────────────

            if hwnd is None:
                target = available
            elif _is_f11_fullscreen(hwnd):
                target = full
            else:
                frame = _hwnd_logical_rect(hwnd)
                if frame is None:
                    target = available
                else:
                    base = frame.intersected(available)
                    if base.width() < 50 or base.height() < 50:
                        target = available
                    else:
                        if self._addr_bar_px is None:
                            self._addr_bar_px = _measure_addr_bar_px(hwnd)
                        if self._addr_bar_px is not None:
                            new_top = base.top() + self._addr_bar_px
                            if new_top < base.bottom() - 100:
                                target = QRect(base.left(), new_top,
                                               base.width(), base.bottom() - new_top)
                            else:
                                target = base
                        else:
                            target = base

            if target != self._last_target:
                self._last_target = target
                self.setGeometry(target)

        except Exception as e:
            import traceback
            print(f"[qt_overlay] geometry error: {e}", flush=True)
            traceback.print_exc()

    # ── Click-through hover detection ─────────────────────────────────────────

    def _poll_hover(self) -> None:
        try:
            local = self._view.mapFromGlobal(QCursor.pos())
            lx, ly = local.x(), local.y()
            js = (
                "(function(){"
                "  var hp=document.getElementById('historyPanel');"
                "  if(hp && hp.classList.contains('open')) return true;"
                f"  var el=document.elementFromPoint({lx},{ly});"
                f"  return !!(el && el.closest('.card-match,.pinned-inner,.top-left-panel,.history-panel,.history-btn,#_calib_exit,#overlayToggle'));"
                "})()"
            )
            self._view.page().runJavaScript(js, self._on_hover)
        except Exception:
            pass

    def _on_hover(self, is_interactive: bool) -> None:
        want_through = not bool(is_interactive)
        if want_through != self._click_through:
            self._click_through = want_through
            _set_click_through(int(self.winId()), want_through)

    def closeEvent(self, event) -> None:
        if self._calib_timer:
            self._calib_timer.stop()
        for h in self._hooks:
            ctypes.windll.user32.UnhookWinEvent(h)
        super().closeEvent(event)


# ── Entry point ────────────────────────────────────────────────────────────────

def launch() -> None:
    url       = "http://127.0.0.1:8765"
    calibrate = False

    _ALL_BROWSER_EXES = frozenset({
        'chrome.exe', 'msedge.exe', 'brave.exe', 'opera.exe', 'firefox.exe'})

    # Map flag → (Win32 classes, exe names) to restrict tracking to that browser.
    # Chrome_WidgetWin_1 is shared by ALL Chromium-based apps (VSCode, Slack, etc.)
    # so exe filtering is required to distinguish the actual browser.
    _CALIB_FLAGS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
        '--overlay-chrome':  (frozenset({'Chrome_WidgetWin_1'}), frozenset({'chrome.exe'})),
        '--overlay-edge':    (frozenset({'Chrome_WidgetWin_1'}), frozenset({'msedge.exe'})),
        '--overlay-brave':   (frozenset({'Chrome_WidgetWin_1'}), frozenset({'brave.exe'})),
        '--overlay-opera':   (frozenset({'Chrome_WidgetWin_1'}), frozenset({'opera.exe', 'launcher.exe'})),
        '--overlay-firefox': (frozenset({'MozillaWindowClass'}), frozenset({'firefox.exe'})),
        '--overlay-browser': (_BROWSER_CLASSES,                  _ALL_BROWSER_EXES),
    }
    allowed_classes: frozenset[str] | None = None
    allowed_exes:    frozenset[str] | None = None

    for arg in sys.argv[1:]:
        if arg in _CALIB_FLAGS:
            calibrate = True
            allowed_classes, allowed_exes = _CALIB_FLAGS[arg]
        elif not arg.startswith('--'):
            url = arg

    print(f"[qt_overlay] starting — {url}  calibrate={calibrate}", flush=True)
    try:
        app = QApplication.instance() or QApplication(sys.argv)
        app.setApplicationName("PokéScanner Overlay")

        signal.signal(signal.SIGINT, lambda *_: (
            print("\n[qt_overlay] closing overlay...", flush=True),
            app.quit(),
        ))
        # Let Python's signal handler run inside Qt's event loop
        sig_timer = QTimer()
        sig_timer.setInterval(200)
        sig_timer.timeout.connect(lambda: None)
        sig_timer.start()

        win = OverlayWindow(url, calibrate=calibrate,
                            allowed_classes=allowed_classes,
                            allowed_exes=allowed_exes)
        app._overlay_win = win
        print("[qt_overlay] window created, entering event loop", flush=True)
        sys.exit(app.exec())
    except Exception as e:
        import traceback
        print(f"[qt_overlay] FATAL: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    launch()
