"""Stage 1/2 detectors.

Stage 1 — HeuristicDetector: a cheap fire-color + motion filter in OpenCV.
  Runs at full frame rate, needs no model. It is intentionally *sensitive*
  (favours recall) because the Gemma verifier downstream rejects false alarms.

Stage 2 — YoloDetector: optional fire/smoke YOLO model for better precision.
  Only loaded if enabled in config and `ultralytics` is installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    """A candidate fire region in a frame."""
    score: float                       # 0..1 confidence
    area_pct: float                    # % of frame flagged as fire-like
    boxes: list = field(default_factory=list)  # [(x, y, w, h), ...]
    source: str = "heuristic"

    @property
    def is_candidate(self) -> bool:
        return self.score > 0


class HeuristicDetector:
    """Fire-coloured pixels (HSV) that also flicker between frames."""

    def __init__(self, min_fire_area_pct=0.4, motion_required=True):
        self.min_fire_area_pct = min_fire_area_pct
        self.motion_required = motion_required
        self._prev_gray = None

    @staticmethod
    def _fire_color_mask(frame_bgr):
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Fire/flame: hue in red-orange-yellow, high saturation, high value.
        lower1 = np.array([0, 90, 160], dtype=np.uint8)
        upper1 = np.array([35, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower1, upper1)
        # Also catch near-white hot cores (low sat, very high value).
        lower2 = np.array([0, 0, 245], dtype=np.uint8)
        upper2 = np.array([180, 60, 255], dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower2, upper2))
        mask = cv2.medianBlur(mask, 5)
        return mask

    def detect(self, frame_bgr) -> Detection:
        h, w = frame_bgr.shape[:2]
        frame_area = h * w

        color_mask = self._fire_color_mask(frame_bgr)

        # Motion gate: fire flickers. Static orange objects get suppressed.
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.motion_required and self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            motion_mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)[1]
            motion_mask = cv2.dilate(motion_mask, np.ones((5, 5), np.uint8))
            active = cv2.bitwise_and(color_mask, motion_mask)
        else:
            active = color_mask
        self._prev_gray = gray

        fire_pixels = int(cv2.countNonZero(active))
        area_pct = 100.0 * fire_pixels / frame_area

        if area_pct < self.min_fire_area_pct:
            return Detection(score=0.0, area_pct=area_pct)

        # Bounding boxes around the largest fire-like blobs.
        contours, _ = cv2.findContours(
            active, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = []
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            if cv2.contourArea(c) < frame_area * 0.0005:
                continue
            boxes.append(cv2.boundingRect(c))

        # Map area_pct (0.4%..8%+) onto a 0.3..0.95 score, saturating.
        score = min(0.95, 0.3 + (area_pct - self.min_fire_area_pct) / 8.0)
        return Detection(score=round(score, 2), area_pct=round(area_pct, 2),
                         boxes=boxes, source="heuristic")


class YoloDetector:
    """Optional fire/smoke YOLO model. Lazy-imports ultralytics."""

    def __init__(self, weights, conf=0.4):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "YOLO stage enabled but `ultralytics` not installed. "
                "Run: pip install ultralytics"
            ) from e
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, frame_bgr) -> Detection:
        results = self.model.predict(frame_bgr, conf=self.conf, verbose=False)
        boxes = []
        best = 0.0
        h, w = frame_bgr.shape[:2]
        for r in results:
            for b in r.boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
                boxes.append((x1, y1, x2 - x1, y2 - y1))
                best = max(best, float(b.conf[0]))
        area_pct = 0.0  # not meaningful for YOLO; kept for interface parity
        return Detection(score=round(best, 2), area_pct=area_pct,
                         boxes=boxes, source="yolo")
