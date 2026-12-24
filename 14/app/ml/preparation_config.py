from dataclasses import dataclass, fields
from pathlib import Path
import math

import yaml


PREPROCESSING_VERSION = "1.0.0"


@dataclass(frozen=True)
class PdfLimits:
    max_file_bytes: int = 50 * 1024**2
    max_pages: int = 20
    dpi: int = 300
    max_page_pixels: int = 25_000_000

    def __post_init__(self):
        if any(type(getattr(self, field.name)) is not int or getattr(self, field.name) < 1
               for field in fields(self)):
            raise ValueError("PDF limits must be positive integers")
        if self.dpi > 2400:
            raise ValueError("dpi must be between 1 and 2400")


@dataclass(frozen=True)
class CropConfig:
    enabled: bool = False
    margin_fraction: float = 0.04
    foreground_max_gray: int = 245
    min_contrast: int = 10
    min_chroma: int = 16
    min_ink_fraction: float = 0.0004
    min_area_fraction: float = 0.05
    max_area_fraction: float = 0.94

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("crop.enabled must be boolean")
        for value in (self.margin_fraction, self.min_ink_fraction, self.min_area_fraction,
                      self.max_area_fraction):
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError("crop fractions must be in (0, 1]")
        if self.min_area_fraction >= self.max_area_fraction:
            raise ValueError("crop area limits are out of order")
        for value in (self.foreground_max_gray, self.min_contrast, self.min_chroma):
            if type(value) is not int or not 1 <= value <= 255:
                raise ValueError("crop intensities must be integers in [1, 255]")


@dataclass(frozen=True)
class ImageConfig:
    grayscale: bool = False
    denoise_kernel: int = 0
    clahe_clip_limit: float = 0.0
    binarization: str = "none"
    adaptive_block_size: int = 31
    adaptive_constant: float = 9.0
    deskew: bool = False
    max_dimension: int = 0

    def __post_init__(self):
        if type(self.grayscale) is not bool or type(self.deskew) is not bool:
            raise ValueError("grayscale and deskew must be boolean")
        if type(self.denoise_kernel) is not int or self.denoise_kernel not in (0, 3, 5, 7):
            raise ValueError("denoise_kernel must be 0, 3, 5 or 7")
        if self.binarization not in ("none", "otsu", "adaptive"):
            raise ValueError("unknown binarization method")
        if (type(self.adaptive_block_size) is not int or not 3 <= self.adaptive_block_size <= 255
                or self.adaptive_block_size % 2 == 0):
            raise ValueError("adaptive_block_size must be odd and between 3 and 255")
        if type(self.max_dimension) is not int or self.max_dimension < 0:
            raise ValueError("max_dimension must be a nonnegative integer")
        for value in (self.clahe_clip_limit, self.adaptive_constant):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("image parameters must be finite numbers")
        if not 0 <= self.clahe_clip_limit <= 100:
            raise ValueError("clahe_clip_limit must be between 0 and 100")

    @property
    def enabled(self):
        return bool(self.grayscale or self.denoise_kernel or self.clahe_clip_limit
                    or self.binarization != "none" or self.deskew or self.max_dimension)


@dataclass(frozen=True)
class QualityConfig:
    dark_mean: float = 110
    low_contrast_std: float = 8
    blur_laplacian: float = 30
    skew_warning_degrees: float = 3

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("quality thresholds must be finite nonnegative numbers")


@dataclass(frozen=True)
class PreparationConfig:
    pdf: PdfLimits = PdfLimits()
    crop: CropConfig = CropConfig()
    image: ImageConfig = ImageConfig()
    quality: QualityConfig = QualityConfig()


def load_config(path: Path | None, dpi: int | None = None) -> PreparationConfig:
    values = {} if path is None else yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict) or set(values) - {"pdf", "crop", "image", "quality"}:
        raise ValueError("invalid configuration sections")
    pdf = values.get("pdf", {})
    if not isinstance(pdf, dict):
        raise ValueError("invalid PDF configuration")
    if dpi is not None:
        pdf = {**pdf, "dpi": dpi}
    return PreparationConfig(
        pdf=PdfLimits(**pdf),
        crop=CropConfig(**values.get("crop", {})),
        image=ImageConfig(**values.get("image", {})),
        quality=QualityConfig(**values.get("quality", {})),
    )
