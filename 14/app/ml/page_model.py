import hashlib
import json
import math
from pathlib import Path

import cv2

from app.ml.page_classifier import (CONTENT_PREVIEW_SIZE, MIN_CONTENT_STD, MIN_INK_FRACTION,
                                    SVM_TERM_CRITERIA, HogFeatures, HogSvm, PageClassifier)


MODEL_VERSION = "hog-gray-pooled-c0.1-v1"
DATASET_ID = "waybill-v1"
SEED = 20261202
SVM_C = 0.1
UNKNOWN_THRESHOLD = 0.1383
WEIGHTS_NAME = "page-svm.xml"
METADATA_NAME = "metadata.json"


class PageModelError(Exception):
    def __init__(self, status: str):
        self.status = status
        super().__init__(f"page_model_{status}")


def model_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def approved_features():
    return HogFeatures("gray", pool_blocks=True)


def approved_parameters():
    features = approved_features()
    hog = features.descriptor
    return {
        "preprocessing": {"color": "grayscale", "preserve_aspect_ratio": True, "padding": "center_white",
                          "downscale_interpolation": "INTER_AREA", "upscale_interpolation": "INTER_LINEAR",
                          "content_preview_max_px": CONTENT_PREVIEW_SIZE, "min_content_std": MIN_CONTENT_STD,
                          "min_ink_fraction": MIN_INK_FRACTION},
        "hog": {"canvas_px": list(features.canvas_size), "block_px": list(features.block_size),
                "stride_px": list(features.stride), "cell_px": list(features.cell_size),
                "orientation_bins": features.bins, "pool_grid": list(features.pool_grid),
                "descriptor_size": math.prod(features.pool_grid) * math.prod(
                    b // c for b, c in zip(features.block_size, features.cell_size, strict=True)) * features.bins,
                "derivative_aperture": hog.derivAperture, "win_sigma": hog.winSigma,
                "histogram_normalization": "L2Hys", "l2_hys_threshold": hog.L2HysThreshold,
                "gamma_correction": hog.gammaCorrection, "pyramid_levels": hog.nlevels,
                "signed_gradient": hog.signedGradient},
        "svm": {"type": "C_SVC", "kernel": "LINEAR", "c": SVM_C, "term_criteria": list(SVM_TERM_CRITERIA),
                "labels": {"front": 1, "back": -1}},
        "decision_score": "absolute_raw_svm_margin",
        "unknown_threshold": UNKNOWN_THRESHOLD,
        "unknown_threshold_provisional": True,
    }


def load_page_model(directory: Path) -> PageClassifier:
    weights = directory / WEIGHTS_NAME
    try:
        with weights.open("rb") as stream:
            xml = stream.read()
    except FileNotFoundError as exc:
        raise PageModelError("missing") from exc
    except OSError as exc:
        raise PageModelError("invalid") from exc
    try:
        meta = json.loads((directory / METADATA_NAME).read_bytes())
        params = approved_parameters()
        if (meta["schema_version"] != 1 or meta["model_version"] != MODEL_VERSION
                or meta["parameters"] != params or meta["opencv_version"] != cv2.__version__
                or meta["seed"] != SEED or meta["dataset_id"] != DATASET_ID
                or meta["training_data"]["split"] != "train"
                or meta["model_sha256"] != hashlib.sha256(xml).hexdigest()):
            raise PageModelError("invalid")
        # Load the same bytes whose checksum was verified.
        storage = cv2.FileStorage(xml.decode("utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            model = cv2.ml.SVM_create()
            model.read(storage.getFirstTopLevelNode())
        finally:
            storage.release()
        if (not model.isTrained() or model.getVarCount() != params["hog"]["descriptor_size"]
                or model.getType() != cv2.ml.SVM_C_SVC or model.getKernelType() != cv2.ml.SVM_LINEAR
                or not math.isclose(model.getC(), SVM_C) or model.getTermCriteria() != SVM_TERM_CRITERIA):
            raise PageModelError("invalid")
    except (OSError, ValueError, KeyError, TypeError, cv2.error, SystemError) as exc:
        raise PageModelError("invalid") from exc
    return PageClassifier(HogSvm(approved_features(), model, MODEL_VERSION), UNKNOWN_THRESHOLD)
