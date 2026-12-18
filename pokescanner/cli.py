"""PokéScanner command-line entry point.

Usage:
  py main.py                  # Live scanning (continuous)
  py main.py --demo           # Test with image files
  py main.py --select-roi     # Re-select capture region
  py main.py --monitor 1      # Use secondary monitor
"""

import logging

# Suppress noisy HF Hub unauthenticated-request warnings (models are cached locally)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)

import sys
import json
import argparse

from pokescanner.paths import PROJECT_ROOT
from pokescanner.app.startup import load_settings, check_data_ready
from pokescanner.app.scanner import run_scanner
from pokescanner.app.demo import run_demo
from pokescanner.app.slab_tests import run_slab_test, run_slab_price_test
from pokescanner.app.roi import select_roi_interactive

if sys.platform != "win32":
    print("⚠  PokéScanner requires Windows (DXcam uses DXGI)")


def main():
    parser = argparse.ArgumentParser(description="PokéScanner")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--slab-test", action="store_true", help="Test slab detection on image files")
    parser.add_argument("--test-slab-prices", metavar="IMAGE", nargs="?", const="__interactive__",
                        help="Full integration test: card ID + graded prices + population")
    parser.add_argument("--select-roi", action="store_true")
    parser.add_argument("--overlay", action="store_true", help="Transparent always-on-top overlay window")
    parser.add_argument("--overlay-chrome",  action="store_true", help="Overlay: calibrate + track Chrome only")
    parser.add_argument("--overlay-edge",    action="store_true", help="Overlay: calibrate + track Edge only")
    parser.add_argument("--overlay-firefox", action="store_true", help="Overlay: calibrate + track Firefox only")
    parser.add_argument("--overlay-brave",   action="store_true", help="Overlay: calibrate + track Brave only")
    parser.add_argument("--overlay-opera",   action="store_true", help="Overlay: calibrate + track Opera only")
    parser.add_argument("--monitor", type=int, default=0)
    parser.add_argument("--log-latency", action="store_true",
                        help="Write per-frame stage + capture-to-overlay timings to output/latency_*.csv")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║  PokéScanner — Live Pokémon TCG Card Recognition ║")
    print("║  Free • Local • Sub-100ms • RTX GPU Accelerated  ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    settings = load_settings()

    print("  ── Data Check ──")
    status, all_ready = check_data_ready()
    print()

    if not all_ready:
        print("  Some data is missing.")
        return

    if args.demo:
        run_demo(settings)
    elif args.test_slab_prices is not None:
        img = None if args.test_slab_prices == "__interactive__" else args.test_slab_prices
        run_slab_price_test(settings, start_image=img)
    elif args.slab_test:
        run_slab_test(settings)
    else:
        roi_path = PROJECT_ROOT / "configs" / "roi.json"
        if args.select_roi or not roi_path.exists():
            print("  No capture region set.\n")
            if select_roi_interactive(args.monitor) is None:
                return
        else:
            with open(roi_path) as f:
                print(f"  Using saved region: {tuple(json.load(f)['region'])}")
            print(f"  (--select-roi to change)\n")
        _overlay_flag = (
            '--overlay-chrome'  if args.overlay_chrome  else
            '--overlay-edge'    if args.overlay_edge    else
            '--overlay-firefox' if args.overlay_firefox else
            '--overlay-brave'   if args.overlay_brave   else
            '--overlay-opera'   if args.overlay_opera   else
            None
        )
        run_scanner(settings,
                    overlay_window=args.overlay or _overlay_flag is not None,
                    overlay_flag=_overlay_flag,
                    log_latency=args.log_latency)
