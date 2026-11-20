"""
PokéScanner — Export YOLO models to TensorRT engines

Run once after installing TensorRT. The compiled .engine files are cached
to disk and loaded automatically by main.py on next startup.

Usage:
  py scripts/training/export_trt.py
  py scripts/training/export_trt.py --card-only
  py scripts/training/export_trt.py --slab-only
  py scripts/training/export_trt.py --card-only --slab-only   # (both, same as default)

The .engine files are GPU-specific — if you change GPUs, re-run this script.
"""

from pathlib import Path
from ultralytics import YOLO
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def export(pt_name: str, imgsz: int):
    pt_path = MODELS_DIR / pt_name
    engine_path = pt_path.with_suffix(".engine")

    if not pt_path.exists():
        print(f"  ✗ {pt_name} not found — skipping")
        return

    if engine_path.exists():
        print(f"  ✓ {engine_path.name} already exists — delete it to re-export")
        return

    print(f"  Exporting {pt_name} → {engine_path.name}  (imgsz={imgsz})")
    print(f"  This takes 2–5 minutes on first run...")
    
    model = YOLO(str(pt_path))
    model.export(
        format="engine",
        half=True,       
        device=0,
        imgsz=imgsz,
        simplify=True,
    )
    
    if engine_path.exists():
        mb = engine_path.stat().st_size / 1_048_576
        print(f"  ✓ Saved: {engine_path.name}  ({mb:.0f} MB)")
    else:
        print(f"  ⚠ Export finished but .engine not found at expected path")
        print(f"    Check: {MODELS_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Export YOLO models to TensorRT engines")
    parser.add_argument("--card-only", action="store_true", help="Export only card_detector.pt")
    parser.add_argument("--slab-only", action="store_true", help="Export only slab_detector.pt")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════╗")
    print("║  PokéScanner — TensorRT Model Export      ║")
    print("╚══════════════════════════════════════════╝")
    print()

    try:
        import tensorrt as trt
        print(f"  TensorRT {trt.__version__} found")
    except ImportError:
        print("  ✗ TensorRT not installed. Run: pip install tensorrt")
        return

    print()

    # Default behavior: export both
    export_card = True
    export_slab = True

    # Apply flags
    if args.card_only and args.slab_only:
        print("  Both --card-only and --slab-only used. Exporting both.")
    elif args.card_only:
        export_slab = False
        print("  → Card-only mode enabled")
    elif args.slab_only:
        export_card = False
        print("  → Slab-only mode enabled")

    if export_card:
        export("card_detector.pt", imgsz=640)
        print()

    if export_slab:
        export("slab_detector.pt", imgsz=1024)
        print()

    print("  Done. Restart main.py to use the TRT engines.")


if __name__ == "__main__":
    main()