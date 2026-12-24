from dataclasses import dataclass
import re
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np

from app.ml.preprocessing import clahe, grayscale, otsu, resize_proportional


PAGE_TYPES = ("front", "back", "unknown")
MIN_CONTENT_STD = 3.0
MIN_INK_FRACTION = 0.002
CONTENT_PREVIEW_SIZE = 256
SVM_TERM_CRITERIA = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 1000, float(np.finfo(np.float32).eps))
_LABELS = {1: "front", -1: "back"}
_OCR_RULES = {
    "front": {
        "title": (3, r"путев\w*\s+лист\w*"),
        "vehicle_plate": (2, r"государств\w*\s+регистрац\w*|регистрац\w*\s+номер"),
        "vehicle_model": (2, r"(?:марка|модель)\s+(?:и\s+модель\s+)?автомобил"),
        "odometer": (2, r"спидометр|одометр"),
        "departure": (1, r"выезд\w*\s+из\s+гаража|при\s+выезде"),
        "return": (1, r"возвращ\w*\s+в\s+гараж|при\s+возвращ"),
    },
    "back": {
        "working_hours": (2, r"врем\w*\s+работ\w*|час\w*\s+(?:работ\w*|в\s+наряд\w*)|в\s+наряде"),
        "distance": (2, r"(?:пройден\w*|общ\w*)\s+(?:километр\w*|пробег\w*)|километраж"),
        "work": (2, r"выполнен\w*\s+(?:работ\w*|задани\w*)|результат\w*\s+работ\w*"),
        "fuel": (2, r"движени\w*\s+(?:горюч\w*|топлив\w*)|расход\w*\s+(?:горюч\w*|топлив\w*)"),
        "transport": (1, r"перевезен\w*|ездок\s+с\s+грузом|простой\s+под"),
    },
}


@dataclass(frozen=True)
class PageReference:
    source_document_id: str
    page_id: str
    page_index: int

    def __post_init__(self):
        if (not self.source_document_id or not self.page_id
                or type(self.page_index) is not int or self.page_index < 1):
            raise ValueError("Invalid page reference")


@dataclass(frozen=True)
class PagePrediction:
    source_document_id: str
    page_id: str
    page_index: int
    page_type: str
    method: str
    model_version: str
    decision_score: float | None = None
    processing_time_ms: float = 0.0
    warnings: tuple[str, ...] = ()


class PageMethod(Protocol):
    method: str
    model_version: str

    def predict(self, image: np.ndarray) -> tuple[str, float, tuple[str, ...]]: ...


class PageClassifier:
    def __init__(self, backend: PageMethod, threshold: float):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Invalid decision threshold")
        self.backend = backend
        self.threshold = threshold

    def classify(self, page: PageReference, image: np.ndarray | None) -> PagePrediction:
        start = perf_counter()
        score = None
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim not in (2, 3) or min(image.shape[:2]) < 8
                or (image.ndim == 3 and image.shape[2] != 3)):
            page_type, warnings = "unknown", ("invalid_image",)
        else:
            preview, _ = resize_proportional(grayscale(image), CONTENT_PREVIEW_SIZE)
            if (np.std(preview) < MIN_CONTENT_STD
                    or cv2.countNonZero(255 - otsu(preview)) / preview.size < MIN_INK_FRACTION):
                page_type, warnings = "unknown", ("insufficient_visible_content",)
            else:
                page_type, score, warnings = self.backend.predict(image)
                if page_type != "unknown" and score < self.threshold:
                    page_type, warnings = "unknown", (*warnings, "low_decision_score")
        return PagePrediction(page.source_document_id, page.page_id, page.page_index, page_type,
                              self.backend.method, self.backend.model_version, score,
                              (perf_counter() - start) * 1000, warnings)


class HogFeatures:
    canvas_size = (192, 144)
    block_size = (24, 24)
    stride = (12, 12)
    cell_size = (12, 12)
    bins = 9
    pool_grid = (5, 4)

    def __init__(self, preprocessing: str, pool_blocks: bool = False):
        if preprocessing not in {"gray", "clahe", "otsu"}:
            raise ValueError("Unsupported HOG preprocessing")
        self.preprocessing = preprocessing
        self.pool_blocks = pool_blocks
        self.descriptor = cv2.HOGDescriptor(self.canvas_size, self.block_size, self.stride, self.cell_size, self.bins)

    def extract(self, image: np.ndarray) -> np.ndarray:
        gray = grayscale(image)
        height, width = gray.shape
        canvas_width, canvas_height = self.canvas_size
        scale = min(canvas_width / width, canvas_height / height)
        resized = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        if self.preprocessing != "gray":
            resized = clahe(resized) if self.preprocessing == "clahe" else otsu(resized)
        h, w = resized.shape
        top, left = (canvas_height - h) // 2, (canvas_width - w) // 2
        canvas = np.full((canvas_height, canvas_width), 255, dtype=np.uint8)
        canvas[top:top + h, left:left + w] = resized
        features = self.descriptor.compute(canvas).ravel()
        if not self.pool_blocks:
            return features
        # OpenCV lays out the 15 x 11 overlapping blocks with x as the outer axis.
        blocks = features.reshape(15, 11, 36)
        return np.concatenate([region.mean(axis=(0, 1))
                               for columns in np.array_split(blocks, self.pool_grid[0], axis=0)
                               for region in np.array_split(columns, self.pool_grid[1], axis=1)])


def fit_svm(features, labels, c: float):
    encoded = np.array([{"front": 1, "back": -1}[label] for label in labels], dtype=np.int32)
    if set(encoded) != {1, -1}:
        raise ValueError("Both front and back are required for SVM training")
    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(cv2.ml.SVM_LINEAR)
    model.setC(c)
    model.setTermCriteria(SVM_TERM_CRITERIA)
    if not model.train(np.asarray(features, dtype=np.float32), cv2.ml.ROW_SAMPLE, encoded):
        raise RuntimeError("SVM training failed")
    return model


def svm_predictions(model, features):
    samples = np.asarray(features, dtype=np.float32)
    labels = model.predict(samples)[1].ravel()
    margins = model.predict(samples, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel()
    return [(_LABELS[int(label)], abs(float(margin))) for label, margin in zip(labels, margins, strict=True)]


class HogSvm:
    method = "hog_svm"

    def __init__(self, features: HogFeatures, model, model_version: str):
        self.features = features
        self.model = model
        self.model_version = model_version

    def predict(self, image):
        label, margin = svm_predictions(self.model, [self.features.extract(image)])[0]
        return label, margin, ()


def score_ocr_headings(lines):
    normalized = re.sub(r"[^а-яё\s]", " ", " ".join(lines).lower().replace("ё", "е"))
    weights = {side: sum(weight for weight, pattern in rules.values() if re.search(pattern, normalized))
               for side, rules in _OCR_RULES.items()}
    front, back = weights["front"], weights["back"]
    if front == back:
        return "unknown", 0.0, ("conflicting_headings" if front else "no_supported_headings",)
    return ("front" if front > back else "back"), float(abs(front - back)), ()


class OcrRules:
    method = "ocr_rules"
    model_version = "easyocr-ru-en-headings-v1"

    def __init__(self, reader, max_dimension: int = 1700):
        self.reader = reader
        self.max_dimension = max_dimension

    def predict(self, image):
        preview, _ = resize_proportional(grayscale(image), self.max_dimension)
        lines = self.reader.readtext(preview, detail=0, paragraph=False, workers=0,
                                     canvas_size=self.max_dimension, mag_ratio=1.0)
        return score_ocr_headings(lines)
