"""Demo mode: recognise cards from image files (`py main.py --demo`)."""

import time
from pathlib import Path

from pokescanner.paths import PROJECT_ROOT, OUTPUT_DIR
from pokescanner.app.startup import inject_card_backs

# Phone photos (3024×4032) are downscaled to stream size: the OpenCV fallback's thresholds are in
# pixels, and at full resolution it crops the artwork box of samples/IMG_2960.jpeg instead of the card.
STREAM_MAX_SIDE = 1920


def _run_demo_mode(encoder, searcher, price_db, card_detector, fallback_detector=None):
    import cv2

    print("\n  ═══ DEMO MODE ═══")
    print("  Enter a path to a card image to test recognition.")
    print("  Type 'quit' to exit.\n")

    while True:
        path = input("  Image path: ").strip().strip('"').strip("'")
        if path.lower() in ("quit", "exit", "q"):
            break

        if not Path(path).exists():
            print(f"    ✗ File not found: {path}")
            continue

        frame = cv2.imread(path)
        if frame is None:
            print(f"    ✗ Could not read image: {path}")
            continue

        h, w = frame.shape[:2]
        if max(h, w) > STREAM_MAX_SIDE:
            scale = STREAM_MAX_SIDE / max(h, w)
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

        pipeline_start = time.perf_counter()
        detections = card_detector.detect(frame)
        via = ""
        if not detections and fallback_detector is not None:
            detections = fallback_detector.detect(frame)
            via = " by OpenCV fallback"

        emb_full = encoder.encode(frame)
        matches_full = searcher.search(emb_full, top_k=5)

        matches = matches_full
        used_crop = False
        if detections and detections[0].cropped is not None:
            emb_crop = encoder.encode(detections[0].cropped)
            matches_crop = searcher.search(emb_crop, top_k=5)
            if matches_crop[0].score > matches_full[0].score:
                matches = matches_crop
                used_crop = True

        pipeline_ms = (time.perf_counter() - pipeline_start) * 1000

        src = "CROP" if used_crop else "FULL"
        print(f"\n    Detected {len(detections)} card(s){via} — using {src}")
        print(f"    Pipeline: {pipeline_ms:.1f}ms")

        for i, m in enumerate(matches):
            card = price_db.lookup(m.card_id)
            name = card.name if card else m.card_id
            set_name = card.set_name if card else ""
            marker = "→" if i == 0 else " "
            print(f"    {marker} #{i+1}: {name} ({set_name}) — {m.score:.3f}")

        debug_dir = OUTPUT_DIR / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        if detections:
            debug_frame = card_detector.debug_draw(frame, detections)
            cv2.imwrite(str(debug_dir / f"debug_{Path(path).stem}.jpg"), debug_frame)
            if detections[0].cropped is not None:
                cv2.imwrite(str(debug_dir / f"crop_{Path(path).stem}.jpg"), detections[0].cropped)
        print()


def run_demo(settings: dict):
    print("\n  Loading all models and data into memory...")
    start_load = time.time()

    from pokescanner.recognition.clip_encoder import CLIPEncoder
    from pokescanner.recognition.faiss_search import FAISSSearch
    from pokescanner.pricing.price_db import PriceDB
    from pokescanner.detection.card_detector import CardDetector

    clip_settings = settings.get("recognition", {})
    encoder = CLIPEncoder(
        model_name=clip_settings.get("clip_model", "ViT-H-14"),
        pretrained=clip_settings.get("clip_pretrained", "laion2b_s32b_b79k"),
    )
    print(f"    ✓ CLIP encoder loaded ({encoder.backend})")

    searcher = FAISSSearch(use_gpu=False)
    print(f"    ✓ FAISS index loaded")

    # Inject backs into demo mode too
    n_backs = inject_card_backs(encoder, searcher)
    if n_backs:
        print(f"    ✓ Card backs injected ({n_backs})")

    price_db = PriceDB()
    print(f"    ✓ Price database loaded ({price_db.total_cards:,} cards)")

    yolo_path = PROJECT_ROOT / "models" / "card_detector.pt"
    card_detector = CardDetector(yolo_model_path=yolo_path if yolo_path.exists() else None)
    # Demo only. The YOLO model was trained on stream frames (card ≤ 34% of the frame) and finds
    # nothing in close-up photos like samples/*.jpeg (card ≈ 50%). The live scanner keeps YOLO alone
    # because it was trained with negatives to stay quiet when no card is shown.
    fallback_detector = CardDetector() if card_detector.yolo_model else None

    print(f"\n  All systems ready in {time.time() - start_load:.1f}s")
    _run_demo_mode(encoder, searcher, price_db, card_detector, fallback_detector)
