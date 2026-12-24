from dataclasses import dataclass, fields
import math

import cv2
import numpy as np

from app.ml.document_cropper import document_crop
from app.ml.preparation_config import CropConfig
from app.ml.preprocessing import grayscale, translate


METHODS = {
    "baseline": "Текущий алгоритм",
    "otsu": "Otsu",
    "components": "Связанные компоненты",
    "morphology": "Морфологическое открытие",
    "merge": "Объединение близких областей",
    "profiles": "Профили плотности",
    "combined": "Комбинированный",
}

BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class ExperimentConfig:
    margin_fraction: float = 0.04
    min_area_fraction: float = 0.05
    max_area_fraction: float = 0.94
    min_side_fraction: float = 0.12
    component_area_fraction: float = 0.000015
    opening_fraction: float = 0.0015
    merge_radius_fraction: float = 0.012
    profile_density: float = 0.007
    min_agreement: float = 0.60
    grayscale_speck_area_fraction: float = 0.000002
    grayscale_speck_span_fraction: float = 0.0025
    protected_chroma: int = 12
    strong_chroma: int = 36
    isolated_color_max_pixels: int = 2
    weak_contrast: int = 5
    local_contrast: int = 3

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in {"protected_chroma", "strong_chroma", "isolated_color_max_pixels",
                              "weak_contrast", "local_contrast"}:
                if type(value) is not int or not 1 <= value <= 255:
                    raise ValueError(f"{field.name} must be an integer in [1, 255]")
            elif type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError(f"{field.name} must be in (0, 1]")
        if self.min_area_fraction >= self.max_area_fraction:
            raise ValueError("Invalid area interval")
        if self.protected_chroma > self.strong_chroma:
            raise ValueError("Invalid chroma interval")


@dataclass(frozen=True)
class ExperimentResult:
    bbox: BBox
    status: str
    area_fraction: float
    warnings: tuple[str, ...]
    diagnostics: dict

    @property
    def from_original(self):
        return translate(-self.bbox[0], -self.bbox[1])

    @property
    def to_original(self):
        return translate(self.bbox[0], self.bbox[1])


def crop_rgb(rgb: np.ndarray, bbox: BBox) -> np.ndarray:
    left, top, right, bottom = bbox
    height, width = rgb.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Crop is outside the original image")
    return rgb[top:bottom, left:right]


def _bounds(mask: np.ndarray) -> BBox | None:
    x, y, width, height = cv2.boundingRect(mask)
    return (x, y, x + width, y + height) if width and height else None


def _area(bbox: BBox) -> int:
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])


def _union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _agreement(a: BBox, b: BBox) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / (_area(a) + _area(b) - overlap)


def _filtered(mask: np.ndarray, min_area: int, max_speck_span: int | None = None) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8, ltype=cv2.CV_32S)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    if max_speck_span is not None:
        extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        keep |= extent > max_speck_span
    keep[0] = False
    return (keep[labels].astype(np.uint8) * 255)


def _opened(mask: np.ndarray, short_side: int, config: ExperimentConfig) -> np.ndarray:
    side = max(3, round(short_side * config.opening_fraction) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _merged(mask: np.ndarray, short_side: int, min_area: int, config: ExperimentConfig) -> np.ndarray:
    radius = max(1, round(short_side * config.merge_radius_fraction))
    side = 2 * radius + 1
    expanded = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (side, side)))
    count, labels = cv2.connectedComponents(expanded, connectivity=8, ltype=cv2.CV_32S)
    ink = mask > 0
    population = np.bincount(labels[ink], minlength=count)
    keep = population >= min_area
    keep[0] = False
    return ((keep[labels] & ink).astype(np.uint8) * 255)


def _profiles(mask: np.ndarray, density: float) -> BBox | None:
    threshold = 255 * density
    rows = np.flatnonzero(cv2.reduce(mask, 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F).ravel() >= threshold)
    columns = np.flatnonzero(cv2.reduce(mask, 0, cv2.REDUCE_AVG, dtype=cv2.CV_32F).ravel() >= threshold)
    if not (rows.size and columns.size):
        return None
    return int(columns[0]), int(rows[0]), int(columns[-1] + 1), int(rows[-1] + 1)


def _proposal(mask, method, config):
    short_side = min(mask.shape)
    min_area = max(6, math.ceil(mask.size * config.component_area_fraction))
    if method == "otsu":
        return _bounds(mask), None
    if method == "components":
        return _bounds(_filtered(mask, min_area)), None
    if method == "morphology":
        return _bounds(_opened(mask, short_side, config)), None
    if method == "merge":
        return _bounds(_merged(mask, short_side, min_area, config)), None
    if method == "profiles":
        return _profiles(mask, config.profile_density), None

    seed = cv2.bitwise_or(_filtered(mask, min_area), _opened(mask, short_side, config))
    merged = _merged(seed, short_side, min_area, config)
    contour_bbox = _bounds(merged)
    profile_bbox = _profiles(merged, config.profile_density)
    if contour_bbox is None or profile_bbox is None:
        return contour_bbox, 0.0
    return _union(contour_bbox, profile_bbox), _agreement(contour_bbox, profile_bbox)


def _protection(rgb, gray, mask, background, config):
    short_side = min(gray.shape)
    side = max(9, round(short_side * 0.007) | 1)
    local_background = cv2.blur(gray, (side, side))
    gray_evidence = cv2.bitwise_and(
        cv2.compare(gray, background - config.weak_contrast, cv2.CMP_LE),
        cv2.compare(cv2.subtract(local_background, gray), config.local_contrast, cv2.CMP_GE),
    )
    cv2.bitwise_or(gray_evidence, mask, dst=gray_evidence)
    max_speck_area = max(1, math.floor(gray.size * config.grayscale_speck_area_fraction))
    max_speck_span = max(1, math.floor(short_side * config.grayscale_speck_span_fraction))
    gray_guard = _filtered(gray_evidence, max_speck_area + 1, max_speck_span)

    red, green, blue = cv2.split(rgb)
    chroma = cv2.subtract(cv2.max(cv2.max(red, green), blue), cv2.min(cv2.min(red, green), blue))
    color_evidence = cv2.compare(chroma, config.protected_chroma, cv2.CMP_GE)
    color_guard = _filtered(color_evidence, config.isolated_color_max_pixels + 1, 2)
    cv2.bitwise_or(color_guard, cv2.compare(chroma, config.strong_chroma, cv2.CMP_GE), dst=color_guard)
    return gray_guard, color_guard, {
        "discarded_gray_speck_pixels": cv2.countNonZero(gray_evidence) - cv2.countNonZero(gray_guard),
        "discarded_color_speck_pixels": cv2.countNonZero(color_evidence) - cv2.countNonZero(color_guard),
    }


def _outside(mask: np.ndarray, bbox: BBox) -> int:
    return cv2.countNonZero(mask) - cv2.countNonZero(crop_rgb(mask, bbox))


def compare_crop(rgb: np.ndarray, method: str, config: ExperimentConfig) -> ExperimentResult:
    if method not in METHODS:
        raise ValueError("Unknown algorithm")
    height, width = rgb.shape[:2]
    full = (0, 0, width, height)
    if method == "baseline":
        result = document_crop(rgb, CropConfig(enabled=True))
        return ExperimentResult(
            result.bbox, result.status, result.area_fraction,
            () if result.applied else (result.status,),
            {"candidate_bbox": result.bbox if result.applied else None},
        )

    gray = grayscale(rgb)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    background = int(np.searchsorted(histogram.cumsum(), gray.size * 0.90))
    threshold, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    candidate, agreement = _proposal(mask, method, config)
    diagnostics = {
        "candidate_bbox": candidate,
        "background_gray": background,
        "otsu_threshold": threshold,
        "foreground_pixels": cv2.countNonZero(mask),
        "agreement": agreement,
    }
    warnings = []

    def fallback(reason):
        return ExperimentResult(full, reason, 1.0, (*warnings, reason), diagnostics)

    if background < 210:
        return fallback("uncertain_background")
    if candidate is None or diagnostics["foreground_pixels"] < 12:
        return fallback("insufficient_foreground")
    if agreement is not None and agreement < config.min_agreement:
        return fallback("ambiguous_bounds")
    gray_guard, color_guard, protection_stats = _protection(rgb, gray, mask, background, config)
    protected = cv2.bitwise_or(gray_guard, color_guard)
    protected_bbox = _bounds(protected)
    diagnostics.update(protection_stats)
    diagnostics.update({
        "protected_bbox": protected_bbox,
        "protected_gray_outside_candidate": _outside(gray_guard, candidate),
        "protected_color_outside_candidate": _outside(color_guard, candidate),
    })
    if protected_bbox is None:
        return fallback("insufficient_protected_content")
    bbox = _union(candidate, protected_bbox)
    if bbox != candidate:
        warnings.append("expanded_for_protected_content")
    margin = max(4, math.ceil(min(width, height) * config.margin_fraction))
    left, top, right, bottom = bbox
    bbox = (max(0, left - margin), max(0, top - margin),
            min(width, right + margin), min(height, bottom + margin))
    ratio = _area(bbox) / gray.size
    diagnostics["guarded_bbox"] = bbox
    diagnostics["guarded_area_fraction"] = ratio
    if (ratio < config.min_area_fraction or bbox[2] - bbox[0] < width * config.min_side_fraction
            or bbox[3] - bbox[1] < height * config.min_side_fraction):
        return fallback("small_foreground_region")
    if ratio > config.max_area_fraction:
        return fallback("no_safe_reduction")
    diagnostics["protected_pixels_outside_result"] = _outside(protected, bbox)
    if diagnostics["protected_pixels_outside_result"]:
        return fallback("protected_marks_at_risk")
    return ExperimentResult(bbox, "applied", ratio, tuple(warnings), diagnostics)
