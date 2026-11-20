"""
PokéScanner — Slab Grade OCR (EasyOCR fast path)

Replaced GOT-OCR 2.0 (3 s autoregressive LLM) with EasyOCR on a
small downscaled crop.  Target: 30-100 ms on GPU.

Pass 1 — EasyOCR on a max-400px-wide CLAHE crop.  Fast, good for
          large/prominent grade digits.
Pass 2 — EasyOCR on a 2× upscaled crop.  Higher recall for small /
          low-contrast text.  Only called when pass 1 finds nothing.
"""

import numpy as np


# ── Preprocessing helpers ────────────────────────────────────────────────────

def _enhance_fast(crop_bgr):
    """CLAHE on grayscale only (no upscale).  ~0.3 ms."""
    import cv2
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _enhance(crop_bgr):
    """CLAHE + 2× upscale (kept for the pass-2 / test-script path)."""
    import cv2
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    h, w = gray.shape
    upscaled = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(upscaled, cv2.COLOR_GRAY2RGB)


# ── Main class ───────────────────────────────────────────────────────────────

class SlabOCR:
    """Fast OCR reader for graded card slab labels (EasyOCR-based)."""

    def __init__(self, device: str = "cuda"):
        import easyocr
        self.device = device
        gpu = (device != "cpu")
        self._easy_reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, crop_bgr) -> str:
        """Pass-1 OCR: EasyOCR on max-400px-wide CLAHE crop.  ~30-100 ms on GPU."""
        import cv2
        h, w = crop_bgr.shape[:2]
        if w > 400:
            scale = 400 / w
            crop_bgr = cv2.resize(
                crop_bgr, (400, int(h * scale)), interpolation=cv2.INTER_AREA)
        rgb = _enhance_fast(crop_bgr)
        results = self._easy_reader.readtext(rgb, detail=1)
        tokens = [text for (_bbox, text, conf) in results if conf >= 0.1]
        return " ".join(tokens)

    def read_sparse(self, crop_bgr) -> tuple[str, str]:
        """Pass-2 OCR: 2× upscaled crop for small / low-contrast text.
        Only called when pass-1 finds no grade.
        Returns (ocr_text, debug_info).
        """
        rgb = _enhance(crop_bgr)
        results = self._easy_reader.readtext(rgb, detail=1)
        tokens = [text for (_bbox, text, conf) in results if conf >= 0.1]
        combined = " ".join(tokens)
        h, w = crop_bgr.shape[:2]
        return combined, f"easyocr(2x) {len(results)} region(s) on {w}×{h}"
