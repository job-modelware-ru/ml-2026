from dataclasses import dataclass
import math

import cv2
import numpy as np

from app.ml.preprocessing import grayscale
from app.ml.preparation_config import CropConfig


@dataclass(frozen=True)
class CropResult:
    bbox: tuple[int, int, int, int]
    status: str
    area_fraction: float

    @property
    def applied(self):
        return self.status == "applied"


def document_crop(rgb: np.ndarray, config: CropConfig) -> CropResult:
    height, width = rgb.shape[:2]
    full = (0, 0, width, height)
    if not config.enabled:
        return CropResult(full, "disabled", 1.0)

    gray = grayscale(rgb)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    background = int(np.searchsorted(histogram.cumsum(), gray.size * 0.90))
    if background < 210:
        return CropResult(full, "uncertain_background", 1.0)
    threshold = min(config.foreground_max_gray, background - config.min_contrast)
    foreground = cv2.compare(gray, threshold, cv2.CMP_LE)
    # Include chromatic marks even when their grayscale luminance is near white.
    spread = rgb.max(axis=2) - rgb.min(axis=2)
    cv2.bitwise_or(foreground, cv2.compare(spread, config.min_chroma, cv2.CMP_GE), dst=foreground)

    ink = cv2.countNonZero(foreground)
    if ink < max(12, gray.size * config.min_ink_fraction):
        return CropResult(full, "insufficient_foreground", 1.0)
    x, y, box_width, box_height = cv2.boundingRect(foreground)
    if box_width * box_height < gray.size * config.min_area_fraction:
        return CropResult(full, "small_foreground_region", 1.0)
    margin = max(4, math.ceil(min(width, height) * config.margin_fraction))
    bbox = (max(0, x - margin), max(0, y - margin),
            min(width, x + box_width + margin), min(height, y + box_height + margin))
    ratio = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / gray.size
    if ratio > config.max_area_fraction:
        return CropResult(full, "no_safe_reduction", 1.0)
    return CropResult(bbox, "applied", ratio)
