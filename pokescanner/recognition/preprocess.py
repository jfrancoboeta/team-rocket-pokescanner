"""Image preprocessing helpers that need only OpenCV (testable without torch)."""
import cv2
import numpy as np


def downscale_for_clip(image: np.ndarray, target: int) -> np.ndarray:
    """Shrink an image so its shortest side is 2 × target, with area averaging.

    open_clip's own preprocessing resizes with PIL bicubic, which takes ~45 ms on a
    full 1017×1772 stream frame. Area-averaging down to twice the model input first
    leaves PIL a small image, so the result is nearly identical (card crops: top-1
    unchanged on all 41 validation frames) at a fraction of the cost. Images that
    are already small are returned unchanged.
    """
    h, w = image.shape[:2]
    scale = (2 * target) / min(h, w)
    if scale >= 1:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
