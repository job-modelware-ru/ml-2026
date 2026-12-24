from dataclasses import dataclass
import math

import numpy as np

from app.ml.field_detector import Detection


@dataclass(frozen=True)
class FieldCrop:
    detection_id: str
    detection_bbox_xyxy: tuple[float, float, float, float]
    crop_bbox_xyxy: tuple[int, int, int, int]
    original_image_width: int
    original_image_height: int


@dataclass(frozen=True)
class FieldCropper:
    horizontal_padding: float = 0.04
    vertical_padding: float = 0.08

    def __post_init__(self):
        if not (0 <= self.horizontal_padding <= 1 and 0 <= self.vertical_padding <= 1):
            raise ValueError("Invalid crop padding fractions")

    def crop(self, original: np.ndarray, detection: Detection):
        height, width = original.shape[:2]
        if (width, height) != (detection.original_image_width, detection.original_image_height):
            raise ValueError("Detection dimensions differ from original image")
        x0, y0, x1, y1 = detection.bbox_xyxy
        if not all(math.isfinite(x) for x in (x0, y0, x1, y1)) or not (x0 < x1 and y0 < y1):
            raise ValueError("Invalid detection bbox")
        if not (max(0, x0) < min(width, x1) and max(0, y0) < min(height, y1)):
            raise ValueError("Detection bbox is outside the original image")
        dx = (x1-x0)*self.horizontal_padding
        dy = (y1-y0)*self.vertical_padding
        left, top = max(0, math.floor(x0-dx)), max(0, math.floor(y0-dy))
        right, bottom = min(width, math.ceil(x1+dx)), min(height, math.ceil(y1+dy))
        meta = FieldCrop(detection.detection_id, detection.bbox_xyxy, (left, top, right, bottom), width, height)
        return original[top:bottom, left:right].copy(), meta
