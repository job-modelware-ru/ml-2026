import cv2
import numpy as np

from app.ml.preparation_config import QualityConfig
from app.ml.preprocessing import estimate_skew, grayscale, resize_proportional


def page_quality(rgb: np.ndarray, crop_fraction: float, config: QualityConfig) -> dict:
    gray = grayscale(rgb)
    height, width = gray.shape
    mean, deviation = cv2.meanStdDev(gray)
    sample, _ = resize_proportional(gray, 1600)
    laplacian = float(cv2.Laplacian(sample, cv2.CV_32F).var(dtype=np.float64))
    angle = estimate_skew(sample)
    brightness, contrast = float(mean[0, 0]), float(deviation[0, 0])
    warnings = []
    if brightness < config.dark_mean:
        warnings.append("dark_page")
    if contrast < config.low_contrast_std:
        warnings.append("low_contrast")
    if laplacian < config.blur_laplacian:
        warnings.append("low_laplacian_variance")
    if angle is not None and abs(angle) > config.skew_warning_degrees:
        warnings.append("skew")
    return {
        "width": width,
        "height": height,
        "pixel_count": width * height,
        "brightness_mean": brightness,
        "brightness_std": contrast,
        "laplacian_variance": laplacian,
        "laplacian_sample_size": [sample.shape[1], sample.shape[0]],
        "skew_degrees": angle,
        "document_area_fraction": crop_fraction,
        "warnings": warnings,
    }
