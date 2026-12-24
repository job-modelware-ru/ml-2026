import math

import cv2
import numpy as np

from app.ml.exceptions import PreparationError
from app.ml.preparation_config import ImageConfig


def grayscale(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def denoise(image: np.ndarray, kernel: int = 3) -> np.ndarray:
    return cv2.medianBlur(image, kernel)


def clahe(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(grayscale(image))


def otsu(image: np.ndarray) -> np.ndarray:
    return cv2.threshold(grayscale(image), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def adaptive_threshold(image: np.ndarray, block_size: int = 31, constant: float = 9.0) -> np.ndarray:
    return cv2.adaptiveThreshold(grayscale(image), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, constant)


def translate(x: float, y: float) -> np.ndarray:
    return np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])


def transform_bbox(bbox, matrix: np.ndarray) -> tuple[float, float, float, float]:
    left, top, right, bottom = bbox
    corners = np.array([[left, top, 1], [right, top, 1], [right, bottom, 1], [left, bottom, 1]])
    mapped = (corners @ np.asarray(matrix).T)[:, :2]
    return (*mapped.min(axis=0).tolist(), *mapped.max(axis=0).tolist())


def resize_proportional(image: np.ndarray, max_dimension: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    if max(width, height) <= max_dimension:
        return image, np.eye(3)
    scale = max_dimension / max(width, height)
    target = (max(1, round(width * scale)), max(1, round(height * scale)))
    return (cv2.resize(image, target, interpolation=cv2.INTER_AREA),
            np.diag([target[0] / width, target[1] / height, 1.0]))


def estimate_skew(image: np.ndarray) -> float | None:
    gray, _ = resize_proportional(grayscale(image), 1600)
    min_length = max(12, gray.shape[1] // 8)
    edges = cv2.Canny(gray, 50, 150)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=max(15, min_length // 3),
                               minLineLength=min_length, maxLineGap=max(3, min_length // 10))
    if segments is None:
        return None
    angles = []
    for x1, y1, x2, y2 in segments[:, 0]:
        angle = math.degrees(math.atan2(float(y2 - y1), float(x2 - x1)))
        angle = (angle + 90) % 180 - 90
        if abs(angle) <= 12:
            angles.append(angle)
    if len(angles) < 3 or np.percentile(angles, 75) - np.percentile(angles, 25) > 3:
        return None
    return float(np.median(angles))


def correct_skew(image: np.ndarray, angle: float, max_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    rotation = cv2.getRotationMatrix2D((0, 0), angle, 1.0)
    edge_matrix = np.vstack([rotation, (0, 0, 1)])
    left, top, right, bottom = transform_bbox((0, 0, width, height), edge_matrix)
    target = (math.ceil(right - left), math.ceil(bottom - top))
    if target[0] * target[1] > max_pixels:
        raise PreparationError("derived_pixel_limit")
    edge_matrix = translate(-left, -top) @ edge_matrix
    # OpenCV affine matrices use pixel centers. Metadata uses continuous pixel edges.
    center_matrix = translate(-0.5, -0.5) @ edge_matrix @ translate(0.5, 0.5)
    border = 255 if image.ndim == 2 else (255, 255, 255)
    return (cv2.warpAffine(image, center_matrix[:2], target, borderValue=border), edge_matrix)


def prepare_variant(image: np.ndarray, config: ImageConfig, max_pixels: int):
    matrix = np.eye(3)
    warnings = []
    if config.deskew:
        angle = estimate_skew(image)
        if angle is None:
            warnings.append("deskew_uncertain")
        elif abs(angle) >= 0.1:
            try:
                image, matrix = correct_skew(image, angle, max_pixels)
            except PreparationError as exc:
                warnings.append(exc.code)
    if config.max_dimension:
        image, resize_matrix = resize_proportional(image, config.max_dimension)
        matrix = resize_matrix @ matrix
    if config.grayscale:
        image = grayscale(image)
    if config.denoise_kernel:
        image = denoise(image, config.denoise_kernel)
    if config.clahe_clip_limit:
        image = clahe(image, config.clahe_clip_limit)
    if config.binarization == "otsu":
        image = otsu(image)
    elif config.binarization == "adaptive":
        image = adaptive_threshold(image, config.adaptive_block_size, config.adaptive_constant)
    return image, matrix, warnings
