"""
PokéScanner — Card Detector (Phase 4)

Detects all cards visible in a stream frame and picks the "auction card"
— the one being actively presented. Works immediately with OpenCV contour
detection; optionally uses YOLO for higher robustness.

Auction card selection logic:
  1. Largest detected card (closest to camera)
  2. Most centered in frame
  3. Most recently appeared (not static background)
"""

import cv2
import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class DetectedCard:
    """A single detected card in the frame."""
    bbox: tuple  # (x, y, w, h)
    contour: Optional[np.ndarray] = None
    corners: Optional[np.ndarray] = None  # 4 corner points for perspective correction
    area: float = 0.0
    center: tuple = (0, 0)
    center_score: float = 0.0  # 0-1, how centered in frame
    size_score: float = 0.0    # 0-1, relative to frame size
    recency_score: float = 0.0 # 0-1, how recently it appeared
    total_score: float = 0.0
    cropped: Optional[np.ndarray] = None  # Perspective-corrected card image


class CardDetector:
    """
    Detects and crops cards from stream frames.
    
    Primary: OpenCV contour detection (fast, no model needed)
    Optional: YOLO model for higher accuracy in cluttered scenes
    """

    # Standard card aspect ratio (2.5 x 3.5 inches)
    CARD_ASPECT_RATIO = 2.5 / 3.5  # ~0.714
    ASPECT_TOLERANCE = 0.25  # Allow 25% deviation for angled cards

    def __init__(self, yolo_model_path: Optional[Path] = None, min_card_fraction: float = 0.03):
        """
        Args:
            yolo_model_path: Path to YOLO weights (optional)
            min_card_fraction: Minimum card area as fraction of frame (filters tiny bg cards)
        """
        self.min_card_fraction = min_card_fraction
        self.yolo_model = None
        self._prev_detections = []  # For recency scoring

        if yolo_model_path and yolo_model_path.exists():
            self._load_yolo(yolo_model_path)

    def _load_yolo(self, model_path: Path):
        """Load YOLO model for card detection. Prefers TensorRT .engine over .pt."""
        from ultralytics import YOLO
        engine_path = model_path.with_suffix(".engine")

        if engine_path.exists():
            try:
                self.yolo_model = YOLO(str(engine_path), task='obb')
                self._warmup(640)
                print(f"    ✓ Card detector: {engine_path.name} (TRT)")
                return
            except Exception as e:
                print(f"    ⚠ TRT engine failed ({e}) — falling back to PyTorch")

        try:
            self.yolo_model = YOLO(str(model_path), task='obb')
            print(f"    ✓ Card detector: {model_path.name} (PyTorch)")
        except Exception as e:
            print(f"    ⚠ YOLO load failed: {e} — using OpenCV fallback")

    def _warmup(self, imgsz: int) -> None:
        import numpy as np
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self.yolo_model(dummy, verbose=False)

    def detect(self, frame: np.ndarray) -> list[DetectedCard]:
        """
        Detect all cards in the frame.
        
        Args:
            frame: BGR numpy array (full stream frame)
            
        Returns:
            List of DetectedCard sorted by total_score (best first)
        """
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w

        if self.yolo_model:
            detections = self._detect_yolo(frame)
        else:
            detections = self._detect_opencv(frame)

        # Filter: keep only card-sized detections (3-75% of frame)
        # Too small = background card in binder, too large = binder/playmat/whole scene
        min_area = frame_area * 0.03
        max_area = frame_area * 0.75
        detections = [d for d in detections if min_area < d.area < max_area]

        # Score each detection
        max_area = max((d.area for d in detections), default=1)
        for d in detections:
            # Size score: largest = highest
            d.size_score = d.area / max_area

            # Center score: how close to frame center
            frame_cx, frame_cy = frame_w / 2, frame_h / 2
            dx = abs(d.center[0] - frame_cx) / frame_cx
            dy = abs(d.center[1] - frame_cy) / frame_cy
            d.center_score = 1.0 - (dx * 0.5 + dy * 0.5)

            # Recency score: was this card here in the previous frame?
            d.recency_score = self._compute_recency(d)

            # Combined score (size matters most, then center, then recency)
            d.total_score = (
                d.size_score * 0.60 +
                d.recency_score * 0.25 +
                d.center_score * 0.15
            )

        # Sort by total score (best candidate first)
        detections.sort(key=lambda d: d.total_score, reverse=True)

        # Crop the top candidates with perspective correction
        for d in detections[:3]:
            d.cropped = self._crop_and_correct(frame, d)

        # Store for recency comparison in next frame
        self._prev_detections = detections

        return detections

    def detect_auction_card(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Convenience method: detect all cards, return the cropped auction card.
        Returns None if no card detected.
        """
        detections = self.detect(frame)
        if detections and detections[0].cropped is not None:
            return detections[0].cropped
        return None

    def _detect_opencv(self, frame: np.ndarray) -> list[DetectedCard]:
        """
        Detect cards using OpenCV contour analysis.
        Fast (~2ms) and works without any trained model.
        """
        frame_h, frame_w = frame.shape[:2]
        detections = []
        cards_found = set()

        # Try multiple preprocessing strategies
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for edges in self._edge_strategies(frame, gray):
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Sort by area (largest first)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)

            for contour in contours[:20]:  # Only check top 20 by area
                area = cv2.contourArea(contour)
                if area < 1000:
                    continue

                # Get minimum area bounding rectangle
                rect = cv2.minAreaRect(contour)
                box = cv2.boxPoints(rect)
                box = np.intp(box)
                w, h = rect[1]

                if w == 0 or h == 0:
                    continue

                # Check aspect ratio (allow generous tolerance for angled/held cards)
                aspect = min(w, h) / max(w, h)
                if aspect < 0.40 or aspect > 0.95:
                    continue

                # Check that contour fills most of its bounding rect (rectangularity)
                rect_area = w * h
                if rect_area == 0:
                    continue
                rectangularity = area / rect_area
                if rectangularity < 0.70:
                    continue

                # Center of the detection
                M = cv2.moments(contour)
                if M["m00"] == 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                # Deduplicate
                dup = False
                for (px, py) in cards_found:
                    if abs(cx - px) < 80 and abs(cy - py) < 80:
                        dup = True
                        break
                if dup:
                    continue
                cards_found.add((cx, cy))

                # Order corners for perspective transform
                corners = self._order_corners(box.astype(np.float32))

                bx, by, bw, bh = cv2.boundingRect(contour)
                detections.append(DetectedCard(
                    bbox=(bx, by, bw, bh),
                    contour=contour,
                    corners=corners,
                    area=area,
                    center=(cx, cy),
                ))

        return detections

    def _edge_strategies(self, frame: np.ndarray, gray: np.ndarray) -> list:
        """Multiple edge detection strategies for different lighting conditions."""
        strategies = []
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Strategy 1: Canny with low thresholds (catches faint edges)
        edges1 = cv2.Canny(blurred, 20, 80)
        edges1 = cv2.dilate(edges1, np.ones((3, 3)), iterations=2)
        edges1 = cv2.erode(edges1, np.ones((3, 3)), iterations=1)
        strategies.append(edges1)

        # Strategy 2: Canny with medium thresholds
        edges2 = cv2.Canny(blurred, 50, 150)
        edges2 = cv2.dilate(edges2, np.ones((3, 3)), iterations=2)
        strategies.append(edges2)

        # Strategy 3: Adaptive threshold
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 3
        )
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((5, 5)), iterations=2)
        strategies.append(thresh)

        # Strategy 4: Saturation channel (cards are more colorful than tables)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        _, sat_thresh = cv2.threshold(sat, 40, 255, cv2.THRESH_BINARY)
        sat_thresh = cv2.morphologyEx(sat_thresh, cv2.MORPH_CLOSE, np.ones((7, 7)), iterations=3)
        sat_thresh = cv2.morphologyEx(sat_thresh, cv2.MORPH_OPEN, np.ones((5, 5)), iterations=1)
        strategies.append(sat_thresh)

        # Strategy 5: Laplacian edge detection
        lap = cv2.Laplacian(blurred, cv2.CV_64F)
        lap = np.uint8(np.absolute(lap))
        _, lap_thresh = cv2.threshold(lap, 30, 255, cv2.THRESH_BINARY)
        lap_thresh = cv2.dilate(lap_thresh, np.ones((5, 5)), iterations=2)
        strategies.append(lap_thresh)

        return strategies

    def _detect_yolo(self, frame: np.ndarray) -> list[DetectedCard]:
        """Detect cards using YOLO-OBB model (oriented bounding boxes)."""
        results = self.yolo_model(frame, conf=0.30, iou=0.4, verbose=False)
        detections = []

        for result in results:
            # OBB model outputs result.obb with rotated boxes
            if hasattr(result, 'obb') and result.obb is not None and len(result.obb):
                for obb in result.obb:
                    # obb.xyxyxyxy gives 4 corner points of rotated box
                    corners = obb.xyxyxyxy[0].cpu().numpy().astype(np.float32)
                    corners = self._order_corners(corners)

                    # Compute bounding rect and center
                    x_min, y_min = corners.min(axis=0).astype(int)
                    x_max, y_max = corners.max(axis=0).astype(int)
                    w, h = x_max - x_min, y_max - y_min
                    cx = int(corners[:, 0].mean())
                    cy = int(corners[:, 1].mean())
                    area = cv2.contourArea(corners.astype(np.int32))

                    detections.append(DetectedCard(
                        bbox=(x_min, y_min, w, h),
                        corners=corners,
                        area=area,
                        center=(cx, cy),
                    ))

            # Fallback: standard boxes if OBB not available
            elif hasattr(result, 'boxes') and result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    w, h = x2 - x1, y2 - y1
                    cx, cy = x1 + w // 2, y1 + h // 2
                    area = w * h

                    corners = np.array([
                        [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                    ], dtype=np.float32)

                    detections.append(DetectedCard(
                        bbox=(x1, y1, w, h),
                        corners=corners,
                        area=area,
                        center=(cx, cy),
                    ))

        return detections

    def _order_corners(self, pts: np.ndarray) -> np.ndarray:
        """
        Order 4 corner points as: top-left, top-right, bottom-right, bottom-left.
        Required for consistent perspective transform.
        """
        pts = pts.astype(np.float32)

        # Sort by y coordinate (top two, bottom two)
        sorted_by_y = pts[np.argsort(pts[:, 1])]
        top = sorted_by_y[:2]
        bottom = sorted_by_y[2:]

        # Sort top by x (left, right)
        tl, tr = top[np.argsort(top[:, 0])]
        # Sort bottom by x (left, right)
        bl, br = bottom[np.argsort(bottom[:, 0])]

        return np.array([tl, tr, br, bl], dtype=np.float32)

    def _crop_and_correct(self, frame: np.ndarray, detection: DetectedCard) -> Optional[np.ndarray]:
        """
        Crop the card from the frame with perspective correction.
        Applies inward margin + rounded corner mask for clean CLIP input.
        """
        if detection.corners is None:
            x, y, w, h = detection.bbox
            mx, my = int(w * 0.06), int(h * 0.06)
            x, y, w, h = x + mx, y + my, w - 2 * mx, h - 2 * my
            crop = frame[max(0, y):y+h, max(0, x):x+w]
            if crop.size == 0:
                return None
            return self._apply_rounded_mask(crop)

        corners = detection.corners.copy()

        # Only refine corners for OpenCV detections (YOLO is already precise)
        if not self.yolo_model:
            corners = self._refine_corners(frame, corners)

        # Shrink corners inward 6% to cut off table bleed
        corners = self._shrink_corners(corners, factor=0.06)

        # Calculate output size (preserve source resolution)
        w1 = np.linalg.norm(corners[1] - corners[0])
        w2 = np.linalg.norm(corners[2] - corners[3])
        h1 = np.linalg.norm(corners[3] - corners[0])
        h2 = np.linalg.norm(corners[2] - corners[1])

        out_w = int(max(w1, w2))
        out_h = int(max(h1, h2))

        # Enforce card aspect ratio
        card_aspect = 2.5 / 3.5
        if out_w / (out_h + 1e-7) > card_aspect:
            out_h = int(out_w / card_aspect)
        else:
            out_w = int(out_h * card_aspect)

        out_w = max(out_w, 400)
        out_h = max(out_h, 560)

        dst = np.array([
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ], dtype=np.float32)

        try:
            matrix = cv2.getPerspectiveTransform(corners, dst)
            warped = cv2.warpPerspective(
                frame, matrix, (out_w, out_h),
                flags=cv2.INTER_LANCZOS4,
            )

            return self._apply_rounded_mask(warped)
        except cv2.error:
            x, y, w, h = detection.bbox
            crop = frame[max(0,y):y+h, max(0,x):x+w]
            return crop if crop.size > 0 else None

    def _apply_rounded_mask(self, card_img: np.ndarray) -> np.ndarray:
        """Apply rounded corner mask matching real card shape."""
        h, w = card_img.shape[:2]
        radius = int(w * 0.035)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
        cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
        cv2.circle(mask, (radius, radius), radius, 255, -1)
        cv2.circle(mask, (w - radius, radius), radius, 255, -1)
        cv2.circle(mask, (radius, h - radius), radius, 255, -1)
        cv2.circle(mask, (w - radius, h - radius), radius, 255, -1)
        result = card_img.copy()
        result[mask == 0] = 0
        return result

    def _shrink_corners(self, corners: np.ndarray, factor: float = 0.04) -> np.ndarray:
        """
        Move each corner inward toward the center by a percentage.
        This cuts off table bleed and rounded card corners.
        """
        center = corners.mean(axis=0)
        shrunk = corners.copy()
        for i in range(4):
            direction = center - corners[i]
            shrunk[i] = corners[i] + direction * factor
        return shrunk

    def _refine_corners(self, frame: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """
        Refine detected corners by finding actual card edges nearby.
        Uses Hough lines in the neighborhood of each corner to find
        the precise card edge intersection points.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        refined = corners.copy()

        for i in range(4):
            cx, cy = int(corners[i][0]), int(corners[i][1])
            h, w = gray.shape[:2]

            # Extract region around this corner
            margin = 40
            x1 = max(0, cx - margin)
            y1 = max(0, cy - margin)
            x2 = min(w, cx + margin)
            y2 = min(h, cy + margin)
            region = gray[y1:y2, x1:x2]

            if region.size == 0:
                continue

            # Find strong corners in this region using Shi-Tomasi
            local_corners = cv2.goodFeaturesToTrack(
                region, maxCorners=4, qualityLevel=0.3,
                minDistance=10, blockSize=7
            )

            if local_corners is not None and len(local_corners) > 0:
                # Pick the corner closest to our detected position
                local_corners = local_corners.reshape(-1, 2)
                # Convert to frame coordinates
                local_corners[:, 0] += x1
                local_corners[:, 1] += y1

                dists = np.linalg.norm(local_corners - corners[i], axis=1)
                best = local_corners[np.argmin(dists)]

                # Only use if it's reasonably close to the original
                if np.linalg.norm(best - corners[i]) < margin * 0.8:
                    refined[i] = best

        return refined.astype(np.float32)

    def _compute_recency(self, detection: DetectedCard) -> float:
        """
        Score how "new" this detection is. Cards that just appeared
        score higher than ones that have been static.
        """
        if not self._prev_detections:
            return 1.0  # First frame — everything is new

        # Check if a card was in roughly the same position last frame
        for prev in self._prev_detections:
            dx = abs(detection.center[0] - prev.center[0])
            dy = abs(detection.center[1] - prev.center[1])
            size_diff = abs(detection.area - prev.area) / (prev.area + 1e-7)

            if dx < 80 and dy < 80 and size_diff < 0.3:
                # Same card, same position — it's static (background)
                return 0.3

        # New card — wasn't here before
        return 1.0

    def debug_draw(self, frame: np.ndarray, detections: list[DetectedCard]) -> np.ndarray:
        """Draw detection boxes on the frame for debugging."""
        vis = frame.copy()
        for i, d in enumerate(detections):
            color = (0, 255, 0) if i == 0 else (0, 165, 255)
            thickness = 3 if i == 0 else 1

            x, y, w, h = d.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)

            label = f"#{i+1} score:{d.total_score:.2f} size:{d.size_score:.2f}"
            cv2.putText(vis, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 1)

            if d.corners is not None:
                pts = d.corners.astype(int)
                cv2.polylines(vis, [pts], True, color, 2)

        return vis