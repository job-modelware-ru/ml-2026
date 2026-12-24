from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from app.ml.page_classifier import PagePrediction
from app.ml.field_schema import canonical_classes


MODEL_VERSION = "waybill-detector-v1"
MODEL_SHA256 = "8534dca489e667a1770801c7afb7a36e82de09de3a84bd94145bc9517593f350"


@dataclass(frozen=True)
class DetectionConfig:
    candidate_confidence: float = 0.01
    primary_confidence: float = 0.15
    nms_iou: float = 0.70
    imgsz: int = 1280
    max_detections: int = 300

    def __post_init__(self):
        if (not 0 < self.candidate_confidence <= self.primary_confidence <= 1
                or not 0 < self.nms_iou <= 1 or type(self.imgsz) is not int
                or self.imgsz < 32 or self.imgsz % 32
                or type(self.max_detections) is not int or self.max_detections < 1):
            raise ValueError("Invalid detection configuration")


@dataclass
class Detection:
    detection_id: str
    source_document_id: str
    page_id: str
    page_index: int
    page_type: str
    class_id: int
    class_name: str
    confidence: float
    confidence_group: str
    bbox_xyxy: tuple[float, float, float, float]
    bbox_normalized: tuple[float, float, float, float]
    original_image_width: int
    original_image_height: int
    model_version: str
    processing_time_ms: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class PageDetections:
    status: str
    warnings: list[str]
    processing_time_ms: float = 0.0
    detections: list[Detection] = field(default_factory=list)


def verify_bundle(directory: Path, classes):
    with (directory / "best.pt").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    try:
        meta = json.loads((directory / "metadata.json").read_bytes())
    except FileNotFoundError as exc:
        raise ValueError("Missing model metadata") from exc
    if (meta["model_sha256"] != digest or digest != MODEL_SHA256 or meta["model_version"] != MODEL_VERSION
            or meta["status"] != "experimental" or meta["architecture"] != "YOLOv8n Detection"
            or meta["class_names"] != classes):
        raise ValueError("Bundle differs from the approved experimental model")
    return directory / "best.pt"


def _cuda_oom(exc):
    return "out of memory" in str(exc).lower() and "cuda" in str(exc).lower()


class FieldDetector:
    def __init__(self, directory: Path, config: DetectionConfig = DetectionConfig()):
        self.config = config
        self.classes = canonical_classes()
        self.model = None
        try:
            path = verify_bundle(directory, self.classes)
        except FileNotFoundError:
            self.status = "model_missing"
            return
        except (OSError, ValueError, TypeError, KeyError):
            self.status = "model_corrupt"
            return

        import torch

        if not torch.cuda.is_available():
            self.status = "cuda_unavailable"
            return
        from ultralytics import YOLO, settings

        try:
            settings.update({"sync": False})
            model = YOLO(str(path))
            if model.task != "detect" or model.names != dict(enumerate(self.classes)):
                raise ValueError("Checkpoint does not match detector classes")
        except torch.cuda.OutOfMemoryError:
            self.status = "cuda_oom"
            return
        except Exception as exc:
            self.status = "cuda_oom" if _cuda_oom(exc) else "model_corrupt"
            return
        self.model = model
        self.status = "ready"

    def detect(self, rgb: np.ndarray | None, page: PagePrediction) -> PageDetections:
        if self.model is None:
            return PageDetections(self.status, [self.status])
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
                or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8):
            return PageDetections("invalid_image", ["invalid_image"])

        import torch

        started = perf_counter()
        height, width = rgb.shape[:2]
        try:
            # Ultralytics accepts BGR ndarrays and returns xyxy scaled to orig_shape.
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            prediction = self.model.predict(source=bgr, imgsz=self.config.imgsz, device=0,
                                            conf=self.config.candidate_confidence, iou=self.config.nms_iou,
                                            max_det=self.config.max_detections, verbose=False)[0]
            if tuple(prediction.orig_shape) != (height, width):
                return PageDetections("inference_error", ["unexpected_result_geometry"])
            rows = prediction.boxes.data.detach().cpu().tolist()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return PageDetections("cuda_oom", ["cuda_oom"], (perf_counter()-started)*1000)
        except (RuntimeError, ValueError, cv2.error, IndexError) as exc:
            code = "cuda_oom" if _cuda_oom(exc) else "inference_error"
            if code == "cuda_oom":
                torch.cuda.empty_cache()
            return PageDetections(code, [code], (perf_counter()-started)*1000)
        elapsed = (perf_counter()-started)*1000
        result = PageDetections("ready", [], elapsed)
        if len(rows) >= self.config.max_detections:
            result.warnings.append("detection_limit_reached")
        for i, row in enumerate(rows):
            if len(row) != 6:
                result.warnings.append("invalid_detection")
                continue
            *box, confidence, class_value = row
            if not all(math.isfinite(x) for x in row) or class_value not in range(len(self.classes)):
                result.warnings.append("invalid_detection")
                continue
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                result.warnings.append("invalid_detection_bbox")
                continue
            if not self.config.candidate_confidence <= confidence <= 1:
                continue
            class_id = int(class_value)
            group = "primary" if confidence >= self.config.primary_confidence else "candidate"
            warnings = ["low_detection_confidence"] if group == "candidate" else []
            result.detections.append(Detection(
                f"{page.page_id}:{i+1:04d}", page.source_document_id, page.page_id, page.page_index,
                page.page_type, class_id, self.classes[class_id], confidence, group,
                (x0, y0, x1, y1), (x0/width, y0/height, x1/width, y1/height), width, height,
                MODEL_VERSION, elapsed, warnings))
        return result
