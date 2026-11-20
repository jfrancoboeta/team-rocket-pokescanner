"""
PokéScanner — Clean PC Extras Images

Two independent operations:

  1. GARBAGE REMOVAL — uses card NAME + SET NAME keyword matching (reliable).
     YOLO alone is NOT used for deletion — it misses JP/Chinese/Topps/promo cards
     since it was trained only on English TCG cards in stream conditions.
     A card is garbage only when BOTH conditions hold:
       a) YOLO finds no card at conf ≥ 0.35
       b) The name or set contains a known non-card product keyword
             (deck box, sleeve, case, tin, toolkit, energy refill, etc.)

  2. CROP CORRECTION — if YOLO detects a card that doesn't fill the image
     (phone photo with background), perspective-correct and resize to 600×825.
     Clean scans are resized to 600×825 if they aren't already.

Usage:
  py scripts/cleaning/clean_pc_images.py --audit              # Report only, no changes
  py scripts/cleaning/clean_pc_images.py                      # Fix crops + remove garbage
  py scripts/cleaning/clean_pc_images.py --remove-only        # Only remove garbage (no crop fix)
  py scripts/cleaning/clean_pc_images.py --fix-crops-only     # Only fix crops (keep garbage)
"""

import sys
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT  = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
IMAGES_DIR    = PROJECT_ROOT / "data" / "card_images"

TARGET_W, TARGET_H = 600, 825
DETECT_CONF         = 0.35   # low threshold — catches most card formats
SCAN_FILL_RATIO     = 0.85   # card bbox area / image area; above = scan, below = photo

# Product keywords that indicate a non-card item (merchandise, sealed, accessories)
# Multi-word phrases that only appear in product names, never in card names.
NON_CARD_PHRASES = [
    # Boxes / cases
    "deck box", "deck case", "card case", "card sleeve", "card box",
    "booster box", "booster bundle", "booster pack",
    "elite trainer box", "elite trainer kit",
    "carrying case", "collector box", "collector chest", "collectors chest",
    "collector's chest", "album box", "hanger box", "poster pack box",
    "gift box", "mystery box", "starter gift box",
    "pencil case", "cd-rom",
    # Decks / kits / packs (product-level)
    "build & battle", "build and battle",
    "battle deck", "battle box", "vmax battle box",
    "v battle deck", "premier deck holder",
    "prerelease kit", "pre-release kit",
    "sampling pack", "fun pack", "match battle pack",
    "3 card pack", "trade and play kit",
    # Collections (product level — always sold as a sealed box)
    "special collection", "premium collection",
    "pin collection", "figure collection",
    "v collection", "gx collection", "vmax collection", "ex collection",
    "tech sticker collection", "back to school",
    # Accessories
    "playmat", "binder", "portfolio", "sleeves", "plush",
    # Explicit product suffixes used on PC
    "case file", "case file display",
    "special card set", "special set",
    "starter set", "start deck", "starter deck",
]

# Single-word suffixes that end a product name (e.g. "Reshiram Box")
# Excluded: "box topper" is a real card variant, not a product
_BOX_SUFFIX_RE = None  # built lazily


def _name_looks_like_product(name: str, set_name: str) -> bool:
    """Return True if the card name strongly suggests a non-card product."""
    import re
    low = name.lower()

    # Hard exclusion: any name with a card number (e.g. #168, #6, #LIG, #3/SM-P)
    # is a real card regardless of any other keywords — products never have card numbers.
    if re.search(r'#[0-9a-zA-Z]', name):
        return False

    if any(p in low for p in NON_CARD_PHRASES):
        return True

    # "* Box" anywhere (not "box topper" which is a real card variant)
    if re.search(r'\bbox\b', low) and "box topper" not in low:
        return True

    return False


def is_garbage(yolo_detected: bool, card_name: str, set_name: str) -> bool:
    """
    Conservative garbage test — BOTH conditions must be true:
    - YOLO found nothing (unusual format OR genuinely not a card image)
    - AND the card name contains a known non-card product phrase / suffix
    """
    if yolo_detected:
        return False
    return _name_looks_like_product(card_name, set_name)


def load_detector():
    """Load YOLO card detector model directly (skip CardDetector wrapper)."""
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from ultralytics import YOLO
    from pokescanner.detection.card_detector import CardDetector, DetectedCard

    # Resolve model path the same way CardDetector does
    cd = CardDetector.__new__(CardDetector)
    model_path = PROJECT_ROOT / "models" / "card_detector.pt"
    engine_path = model_path.with_suffix(".engine")
    path = engine_path if engine_path.exists() else model_path
    model = YOLO(str(path), task="obb")
    return model, DetectedCard, cd._order_corners if hasattr(cd, "_order_corners") else None


def _order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    sorted_by_y = pts[np.argsort(pts[:, 1])]
    top, bottom = sorted_by_y[:2], sorted_by_y[2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_card(model, DetectedCard, img_bgr: np.ndarray):
    """
    Run YOLO directly on image (no size-filter — needed since scans fill full frame).
    Returns (best_detection, is_photo) or (None, False) if no card found.
    is_photo = True when the detected card covers < SCAN_FILL_RATIO of the image.
    """
    results = model(img_bgr, conf=DETECT_CONF, iou=0.4, verbose=False)
    detections = []

    for result in results:
        if hasattr(result, "obb") and result.obb is not None and len(result.obb):
            for obb in result.obb:
                corners = obb.xyxyxyxy[0].cpu().numpy().astype(np.float32)
                corners = _order_corners(corners)
                x_min, y_min = corners.min(axis=0).astype(int)
                x_max, y_max = corners.max(axis=0).astype(int)
                w, h = x_max - x_min, y_max - y_min
                area = float(cv2.contourArea(corners.astype(np.int32)))
                conf = float(obb.conf[0].cpu())
                detections.append((area, conf, corners, (x_min, y_min, w, h)))
        elif hasattr(result, "boxes") and result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                w, h = x2 - x1, y2 - y1
                corners = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], dtype=np.float32)
                conf = float(box.conf[0].cpu())
                detections.append((w*h, conf, corners, (x1, y1, w, h)))

    if not detections:
        return None, False

    # Pick highest-conf detection
    detections.sort(key=lambda x: x[1], reverse=True)
    area, conf, corners, bbox = detections[0]

    ih, iw = img_bgr.shape[:2]
    fill_ratio = area / (iw * ih) if (iw * ih) > 0 else 1.0
    is_photo = fill_ratio < SCAN_FILL_RATIO

    det = DetectedCard(bbox=bbox, corners=corners, area=area,
                       center=(bbox[0] + bbox[2]//2, bbox[1] + bbox[3]//2))
    return det, is_photo


def crop_and_resize(img_bgr: np.ndarray, detection, is_photo: bool) -> np.ndarray:
    """
    For photos: perspective-correct crop from OBB corners.
    For scans: just resize.
    Always returns TARGET_W × TARGET_H.
    """
    if is_photo and detection.corners is not None:
        corners = detection.corners.copy()

        # Shrink inward 5% to trim edge bleed
        cx = corners[:, 0].mean()
        cy = corners[:, 1].mean()
        corners[:, 0] = cx + (corners[:, 0] - cx) * 0.95
        corners[:, 1] = cy + (corners[:, 1] - cy) * 0.95

        w1 = float(np.linalg.norm(corners[1] - corners[0]))
        w2 = float(np.linalg.norm(corners[2] - corners[3]))
        h1 = float(np.linalg.norm(corners[3] - corners[0]))
        h2 = float(np.linalg.norm(corners[2] - corners[1]))
        out_w = max(int(max(w1, w2)), 200)
        out_h = max(int(max(h1, h2)), 280)

        # Enforce portrait orientation
        if out_w > out_h:
            out_w, out_h = out_h, out_w

        dst = np.array([
            [0, 0], [out_w - 1, 0],
            [out_w - 1, out_h - 1], [0, out_h - 1],
        ], dtype=np.float32)

        try:
            M = cv2.getPerspectiveTransform(corners, dst)
            warped = cv2.warpPerspective(img_bgr, M, (out_w, out_h),
                                         flags=cv2.INTER_LANCZOS4)
            return cv2.resize(warped, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)
        except cv2.error:
            pass

    # Fallback: just resize the full image (scan path or no corners)
    return cv2.resize(img_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit",           action="store_true",
                        help="Report only — no files changed")
    parser.add_argument("--remove-only",     action="store_true",
                        help="Delete garbage only, skip crop fixing")
    parser.add_argument("--fix-crops-only",  action="store_true",
                        help="Fix phone photo crops only, skip garbage removal")
    args = parser.parse_args()

    audit_only  = args.audit
    do_remove   = not args.fix_crops_only
    do_crops    = not args.remove_only

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  PokéScanner — PC Image Cleaner                       ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    # Collect all pc-* images
    pc_dirs = sorted(IMAGES_DIR.glob("pc-*"))
    all_images = []
    for d in pc_dirs:
        all_images.extend(d.glob("*.jpg"))
    print(f"  Found {len(all_images):,} images across {len(pc_dirs)} pc-* folders")

    if not all_images:
        print("  Nothing to do.")
        return

    print("  Loading card detector...")
    model, DetectedCard, _ = load_detector()
    print("  Detector ready.\n")

    garbage   = []   # (path, card_id)
    cropped   = []   # paths where we fixed the crop
    scan_ok   = []   # paths that are clean scans (just resized)
    errors    = []   # paths that failed to read

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    # Build path→card_id reverse map for manifest cleanup
    img_path_to_card_id = {}
    for card_id, info in manifest.items():
        ip = info.get("image_path", "")
        if ip:
            img_path_to_card_id[str(PROJECT_ROOT / ip)] = card_id

    with tqdm(total=len(all_images), desc="  Scanning", unit="img") as pbar:
        for img_path in all_images:
            pbar.set_postfix(garbage=len(garbage), fixed=len(cropped))
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                errors.append(img_path)
                pbar.update(1)
                continue

            card_id   = img_path_to_card_id.get(str(img_path), "")
            info      = manifest.get(card_id, {})
            card_name = info.get("name", "")
            set_name  = info.get("set_name", "")

            detection, is_photo = detect_card(model, DetectedCard, img_bgr)
            yolo_found = detection is not None

            if is_garbage(yolo_found, card_name, set_name):
                garbage.append((img_path, card_id, card_name, set_name))
            elif yolo_found and is_photo:
                cropped.append(img_path)
                if not audit_only and do_crops:
                    fixed = crop_and_resize(img_bgr, detection, is_photo=True)
                    cv2.imwrite(str(img_path), fixed,
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                # Clean scan or undetected-but-valid card — resize if needed
                ih, iw = img_bgr.shape[:2]
                if (iw, ih) != (TARGET_W, TARGET_H):
                    scan_ok.append(img_path)
                    if not audit_only and do_crops:
                        resized = cv2.resize(img_bgr, (TARGET_W, TARGET_H),
                                             interpolation=cv2.INTER_LANCZOS4)
                        cv2.imwrite(str(img_path), resized,
                                    [cv2.IMWRITE_JPEG_QUALITY, 92])

            pbar.update(1)

    print()
    print(f"  ── Results ──────────────────────────────────────────")
    print(f"  Clean scans (resized to 600×825) : {len(scan_ok):>5,}")
    print(f"  Phone photos (crop-corrected)    : {len(cropped):>5,}")
    print(f"  Non-card garbage                 : {len(garbage):>5,}")
    print(f"  Read errors                      : {len(errors):>5,}")

    if garbage:
        print(f"\n  Garbage samples (first 10):")
        for p, _, name, sn in garbage[:10]:
            print(f"    {(name or p.name)[:50]}  |  {sn[:35]}")

    if audit_only:
        print("\n  (audit mode — no changes made)")
        if garbage:
            print(f"  Run without --audit to remove {len(garbage):,} garbage images")
        return

    # Remove garbage
    removed = 0
    if do_remove and garbage:
        print(f"\n  Removing {len(garbage):,} non-card images...")
        for img_path, card_id, *_ in garbage:
            try:
                img_path.unlink(missing_ok=True)
                removed += 1
            except Exception as e:
                print(f"    ✗ {img_path.name}: {e}")
            if card_id and card_id in manifest:
                del manifest[card_id]

        # Save updated manifest
        with open(MANIFEST_PATH, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"  Removed {removed:,} files, updated manifest → {len(manifest):,} cards")

    print()
    print("  ═══ DONE ═══")
    if do_crops:
        print(f"  Fixed crops  : {len(cropped):,} photos + {len(scan_ok):,} scans resized")
    if do_remove:
        print(f"  Deleted      : {removed:,} non-card images")
    print()
    print("  If garbage list looks wrong, re-run with --audit and inspect samples.")
    print("  Next: py scripts/index/build_embeddings.py  (to re-index after changes)")


if __name__ == "__main__":
    main()
