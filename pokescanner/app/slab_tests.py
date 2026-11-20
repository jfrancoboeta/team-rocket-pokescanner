"""Slab test modes (`--slab-test`, `--test-slab-prices`)."""

import time
from pathlib import Path

from pokescanner.paths import PROJECT_ROOT, OUTPUT_DIR
from pokescanner.pricing.slab_prices import GRADE_NAMES
from pokescanner.app.startup import _warmup_yolo, inject_card_backs


def run_slab_test(settings: dict):
    import cv2

    print("\n  Loading slab detection models...")
    start_load = time.time()

    from pokescanner.recognition.clip_encoder import CLIPEncoder
    from pokescanner.recognition.slab_faiss_search import SlabFAISSSearch
    from pokescanner.pricing.slab_prices import SlabPriceLookup

    clip_settings = settings.get("recognition", {})
    encoder = CLIPEncoder(
        model_name=clip_settings.get("clip_model", "ViT-H-14"),
        pretrained=clip_settings.get("clip_pretrained", "laion2b_s32b_b79k"),
    )
    print(f"    ✓ CLIP encoder loaded ({encoder.backend})")

    slab_searcher = None
    slab_index_path = PROJECT_ROOT / "data" / "slab_embeddings" / "faiss_index.bin"
    if slab_index_path.exists():
        slab_searcher = SlabFAISSSearch()
        print(f"    ✓ Slab FAISS loaded ({slab_searcher.n_slabs} embeddings)")
    else:
        print(f"    ✗ Slab FAISS index not found — run: py scripts/index/build_slab_embeddings.py")
        return

    slab_detector = None
    _slab_pt   = PROJECT_ROOT / "models" / "slab_detector.pt"
    _slab_trt  = PROJECT_ROOT / "models" / "slab_detector.engine"
    from ultralytics import YOLO as _YOLO
    if _slab_trt.exists():
        try:
            slab_detector = _YOLO(str(_slab_trt), task='obb')
            _warmup_yolo(slab_detector, 1024)
            print(f"    ✓ Slab detector: {_slab_trt.name} (TRT)")
        except Exception as _e:
            print(f"    ⚠ TRT slab engine failed ({_e}) — falling back to PyTorch")
    if slab_detector is None and _slab_pt.exists():
        slab_detector = _YOLO(str(_slab_pt), task='obb')
        print(f"    ✓ Slab detector: {_slab_pt.name} (PyTorch)")
    if slab_detector is None:
        print(f"    ⚠ Slab detector not found — skipping crop, feeding full image to FAISS")

    slab_lookup = SlabPriceLookup()

    from pokescanner.recognition.slab_ocr import SlabOCR
    ocr_reader = SlabOCR()
    print(f"    ✓ Slab OCR loaded (EasyOCR)")

    debug_dir = OUTPUT_DIR / "slab_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  All ready in {time.time() - start_load:.1f}s")
    print(f"\n  ═══ SLAB DETECTION TEST ═══")
    print(f"  Enter path to a slab image (full frame or close-up).")
    print(f"  Debug crops saved to: {debug_dir}")
    print(f"  Type 'quit' to exit.\n")

    while True:
        path = input("  Image path: ").strip().strip('"').strip("'")
        if path.lower() in ("quit", "exit", "q"):
            break
        if not Path(path).exists():
            print(f"    ✗ File not found: {path}")
            continue

        frame = cv2.imread(path)
        if frame is None:
            print(f"    ✗ Could not read image")
            continue

        print()
        slab_crop = None

        # ── Step 1: YOLO crop ──
        if slab_detector is not None:
            results = slab_detector(frame, conf=0.4, verbose=False)
            obb = results[0].obb if results and results[0].obb is not None else None
            if obb is not None and len(obb) > 0:
                best_idx = obb.conf.argmax()
                pts = obb.xyxyxyxy[best_idx].cpu().numpy().astype(int)
                sx = max(0, pts[:, 0].min())
                sy = max(0, pts[:, 1].min())
                ex = min(frame.shape[1], pts[:, 0].max())
                ey = min(frame.shape[0], pts[:, 1].max())
                slab_crop = frame[sy:ey, sx:ex]
                conf = float(obb.conf[best_idx])
                print(f"  YOLO: label detected (conf {conf:.2f}, {ex-sx}×{ey-sy}px)")
                cv2.imwrite(str(debug_dir / f"crop_{Path(path).stem}.jpg"), slab_crop)
            else:
                print(f"  YOLO: no label detected — using full image")
        else:
            print(f"  YOLO: skipped (model not found) — using full image")

        query_img = slab_crop if (slab_crop is not None and slab_crop.shape[0] > 10) else frame

        # ── Step 2: FAISS company identification ──
        top_matches = slab_searcher.search(encoder.encode(query_img), top_k=3)
        print(f"\n  FAISS top-3:")
        for i, m in enumerate(top_matches):
            marker = "→" if i == 0 else " "
            print(f"    {marker} {m.company:5s} / {m.label_type:20s}  score {m.score:.3f}")

        if not top_matches or top_matches[0].score < 0.65:
            print(f"\n  ✗ No confident match (threshold 0.65)")
            print()
            continue

        best = top_matches[0]
        company = best.company
        label_type = best.label_type
        label_display = label_type.replace("_", " ").upper()
        print(f"\n  *** {company} {label_display} DETECTED *** ({best.score:.3f})")

        # ── Step 3: OCR grade ──
        all_text = ocr_reader.read(query_img)
        print(f"  OCR text: {all_text[:120]}")

        if label_type == "pristine_10":
            grade = "10P"
        elif label_type == "black_label_10":
            grade = "10B"
        else:
            special = slab_lookup.detect_special_grade(all_text, company)
            grade = special if special else slab_lookup.detect_grade(
                all_text, company=company)
            if grade is None:
                focused, tess_dbg = ocr_reader.read_sparse(query_img)
                print(f"  sparse OCR: {tess_dbg}")
                if focused:
                    print(f"  OCR (isolated): {focused[:80]}")
                    grade = slab_lookup.detect_grade(focused, company=company)
                    if grade:
                        all_text = f"{all_text} {focused}".strip()

        if grade:
            grade_num = grade.replace("B", "").replace("P", "")
            grade_name = GRADE_NAMES.get(grade_num, "")
            if grade == "10B":
                grade_name = "Black Label"
            elif grade == "10P":
                grade_name = "Pristine"
            print(f"  Grade: {grade} — {grade_name}")
        else:
            print(f"  Grade: not detected")

        print()


def run_slab_price_test(settings: dict, start_image: str = None):
    """
    Full slab pipeline on still images:
      1. YOLO crop card  → CLIP → FAISS → card identity + market price
      2. YOLO crop label → slab FAISS → company + label_type
      3. EasyOCR → grade
      4. PriceCharting → graded prices + population
    """
    import cv2

    print("\n  Loading models...")
    t0 = time.time()

    from pokescanner.recognition.clip_encoder import CLIPEncoder
    from pokescanner.recognition.faiss_search import FAISSSearch
    from pokescanner.recognition.slab_faiss_search import SlabFAISSSearch
    from pokescanner.pricing.price_db import PriceDB
    from pokescanner.pricing.slab_prices import SlabPriceLookup
    from pokescanner.detection.card_detector import CardDetector

    clip_settings = settings.get("recognition", {})
    encoder = CLIPEncoder(
        model_name=clip_settings.get("clip_model", "ViT-H-14"),
        pretrained=clip_settings.get("clip_pretrained", "laion2b_s32b_b79k"),
    )
    searcher = FAISSSearch(use_gpu=False)
    inject_card_backs(encoder, searcher)
    price_db = PriceDB()

    yolo_path = PROJECT_ROOT / "models" / "card_detector.pt"
    card_detector = CardDetector(yolo_model_path=yolo_path if yolo_path.exists() else None)

    _slab_pt  = PROJECT_ROOT / "models" / "slab_detector.pt"
    _slab_trt = PROJECT_ROOT / "models" / "slab_detector.engine"
    slab_detector = None
    from ultralytics import YOLO as _YOLO
    if _slab_trt.exists():
        try:
            slab_detector = _YOLO(str(_slab_trt), task='obb')
            _warmup_yolo(slab_detector, 1024)
            print(f"    ✓ Slab detector: {_slab_trt.name} (TRT)")
        except Exception as _e:
            print(f"    ⚠ TRT slab engine failed ({_e}) — falling back to PyTorch")
    if slab_detector is None and _slab_pt.exists():
        slab_detector = _YOLO(str(_slab_pt), task='obb')
        print(f"    ✓ Slab detector: {_slab_pt.name} (PyTorch)")

    slab_embeddings_path = PROJECT_ROOT / "data" / "slab_embeddings" / "faiss_index.bin"
    if not slab_embeddings_path.exists():
        print("  ✗ Slab FAISS index not found. Run: py scripts/index/build_slab_embeddings.py")
        return
    slab_searcher = SlabFAISSSearch()
    slab_lookup = SlabPriceLookup()

    from pokescanner.recognition.slab_ocr import SlabOCR
    ocr_reader = SlabOCR()
    print(f"    ✓ Slab OCR loaded (EasyOCR)")

    print(f"  Ready in {time.time() - t0:.1f}s")
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║  SLAB PRICE TEST — full integration          ║")
    print("  ╚══════════════════════════════════════════════╝")
    if slab_detector:
        print(f"  Slab YOLO     : ✓")
    else:
        print(f"  Slab YOLO     : ✗ (no model — full image sent to FAISS)")
    print(f"  Slab FAISS    : ✓ ({slab_searcher.n_slabs} embeddings)")
    print(f"  Type 'quit' to exit\n")

    debug_dir = OUTPUT_DIR / "slab_price_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    def _process(path: str):
        nonlocal ocr_reader

        frame = cv2.imread(path)
        if frame is None:
            print(f"  ✗ Could not read: {path}")
            return

        stem = Path(path).stem
        print(f"\n  Image: {Path(path).name}")
        print(f"  {'─' * 50}")

        # ── Step 1: card identity ──────────────────────────────────────────
        print(f"\n  ── Card Detection ──")
        detections = card_detector.detect(frame)
        emb_full = encoder.encode(frame)
        matches = searcher.search(emb_full, top_k=5)
        used = "FULL"

        if detections and detections[0].cropped is not None:
            emb_crop = encoder.encode(detections[0].cropped)
            m_crop = searcher.search(emb_crop, top_k=5)
            if m_crop[0].score > matches[0].score:
                matches = m_crop
                used = "CROP"
                cv2.imwrite(str(debug_dir / f"{stem}_card_crop.jpg"), detections[0].cropped)

        top = matches[0]
        card_info = price_db.lookup(top.card_id)
        card_price = price_db.get_best_price(top.card_id)
        card_name = card_info.name if card_info else top.card_id
        set_name = card_info.set_name if card_info else ""
        market_price = card_price.display_price if card_price else "N/A"

        conf_str = f"{top.score:.3f}"
        print(f"  Source : {used}")
        print(f"  Match  : {card_name} ({set_name}) — {conf_str}")
        print(f"  Price  : {market_price}")
        for m in matches[1:3]:
            c = price_db.lookup(m.card_id)
            n = c.name if c else m.card_id
            s = c.set_name if c else ""
            print(f"           ↳ {n} ({s}) — {m.score:.3f}")

        # ── Step 2: slab label detection ──────────────────────────────────
        print(f"\n  ── Slab Detection ──")
        slab_crop = None

        if slab_detector is not None:
            results = slab_detector(frame, conf=0.4, verbose=False)
            obb = results[0].obb if results and results[0].obb is not None else None
            if obb is not None and len(obb) > 0:
                best_idx = obb.conf.argmax()
                pts = obb.xyxyxyxy[best_idx].cpu().numpy().astype(int)
                sx, sy = max(0, pts[:, 0].min()), max(0, pts[:, 1].min())
                ex, ey = min(frame.shape[1], pts[:, 0].max()), min(frame.shape[0], pts[:, 1].max())
                if ex - sx > 10 and ey - sy > 10:
                    slab_crop = frame[sy:ey, sx:ex]
                    conf = float(obb.conf[best_idx])
                    print(f"  YOLO   : label detected (conf {conf:.2f}, {ex-sx}×{ey-sy}px)")
                    cv2.imwrite(str(debug_dir / f"{stem}_label_crop.jpg"), slab_crop)
            else:
                print(f"  YOLO   : no label detected — using full image")
        else:
            print(f"  YOLO   : skipped — using full image")

        query_img = slab_crop if (slab_crop is not None) else frame
        top_slabs = slab_searcher.search(encoder.encode(query_img), top_k=3)

        print(f"  FAISS  :", end="")
        for i, m in enumerate(top_slabs):
            marker = " →" if i == 0 else "   "
            print(f"{marker} {m.company}/{m.label_type} ({m.score:.3f})", end="")
        print()

        if not top_slabs or top_slabs[0].score < 0.65:
            print(f"  ✗ No confident slab match (threshold 0.65)")
            return

        best_slab = top_slabs[0]
        company = best_slab.company
        label_type = best_slab.label_type
        label_display = label_type.replace("_", " ").upper()
        print(f"  Result : *** {company} {label_display} *** ({best_slab.score:.3f})")

        # ── Step 3: OCR grade ──────────────────────────────────────────────
        print(f"\n  ── Grade OCR ──")
        all_text = ocr_reader.read(query_img)
        print(f"  OCR    : {all_text}")

        if label_type == "pristine_10":
            grade = "10P"
        elif label_type == "black_label_10":
            grade = "10B"
        else:
            special = slab_lookup.detect_special_grade(all_text, company)
            grade = special if special else slab_lookup.detect_grade(
                all_text, company=company)
            if grade is None:
                focused, tess_dbg = ocr_reader.read_sparse(query_img)
                print(f"  sparse OCR: {tess_dbg}")
                if focused:
                    print(f"  OCR (isolated): {focused}")
                    grade = slab_lookup.detect_grade(focused, company=company)
                    if grade:
                        all_text = f"{all_text} {focused}".strip()

        if not grade:
            print(f"  Grade  : not detected")
            return

        grade_num = grade.replace("B", "").replace("P", "")
        grade_name = GRADE_NAMES.get(grade_num, "")
        if grade == "10B":   grade_name = "Black Label"
        if grade == "10P":   grade_name = "Pristine"
        print(f"  Grade  : {grade} — {grade_name}")

        # ── Step 4: graded prices + population ────────────────────────────
        print(f"\n  ── Graded Prices & Population ──")
        tcg_pid = price_db.get_tcgplayer_pid(top.card_id) if card_info else None
        pc_id = slab_lookup.get_pricecharting_id(tcg_pid) if tcg_pid else None
        print(f"  card_id   : {top.card_id}")
        print(f"  TCGPlayer : {tcg_pid or '✗ not found'}")
        print(f"  PriceChart: {pc_id or '✗ not in mapping'}")
        if not tcg_pid or not slab_lookup.has_mapping(tcg_pid):
            print(f"  ✗ No PriceCharting mapping for this card")
            return

        print(f"  Fetching PriceCharting data...", end="", flush=True)
        graded_prices = slab_lookup.fetch_graded_prices(tcg_pid)
        print(f" done")

        if not graded_prices:
            print(f"  ✗ PriceCharting fetch failed")
            return

        print(f"  Card   : {graded_prices.get('card_name', '')}")
        print(f"  URL    : {graded_prices.get('url', '')}")
        print()

        # Print price table — highlight detected grade
        specific = slab_lookup.get_price_for_grade(graded_prices, company, grade)
        if not specific:
            specific = slab_lookup.estimate_price_for_grade(graded_prices, grade)
        detected_label = specific["label"] if specific else None

        KEY_GRADES = [
            f"{company} 10", "BGS 10 Black", "CGC 10 Pristine",
            "Grade 9.5", "Grade 9", "Grade 8", "Grade 7", "Ungraded",
        ]
        # Always include detected label
        if detected_label and detected_label not in KEY_GRADES:
            KEY_GRADES.insert(0, detected_label)

        print(f"  {'Label':<22} {'Price':>10}   Pop")
        print(f"  {'─'*22} {'─'*10}   {'─'*8}")
        prices = graded_prices.get("prices", {})
        pop_data = graded_prices.get("pop")
        for lbl in KEY_GRADES:
            if lbl not in prices:
                continue
            entry = prices[lbl]
            price_str = entry.get("display") or "-"
            active = "◄" if lbl == detected_label else " "

            # Pop count for this label
            pop_str = ""
            if pop_data:
                grade_for_lbl = lbl.split()[-1]  # "PSA 10" → "10", "Grade 9.5" → "9.5"
                # company for this label row
                row_company = lbl.split()[0] if not lbl.startswith("Grade") else company
                pop_info = slab_lookup.get_pop_info(graded_prices, row_company, grade_for_lbl)
                if pop_info:
                    t_marker = " (total)" if pop_info["is_total"] else ""
                    pop_str = f"{pop_info['count']:>6,}{t_marker}"

            print(f"  {lbl:<22} {price_str:>10}   {pop_str}  {active}")

        print()
        if specific:
            est_marker = " [ESTIMATE]" if specific.get("is_estimate") else ""
            print(f"  >>> {company} {grade} ({grade_name}): {specific['display']}{est_marker} <<<")
        else:
            print(f"  ✗ No price found for {company} {grade}")

        # Population summary
        pop_info = slab_lookup.get_pop_info(graded_prices, company, grade)
        if pop_info:
            t_label = " (total PSA+CGC)" if pop_info["is_total"] else ""
            print(f"  >>> Population {pop_info['label']}: {pop_info['count']:,}{t_label} <<<")

        print()

    if start_image:
        _process(start_image)
    else:
        print("  Enter image path (or 'quit'):\n")
        while True:
            path = input("  > ").strip().strip('"').strip("'")
            if path.lower() in ("quit", "exit", "q"):
                break
            _process(path)
