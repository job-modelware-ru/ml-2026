from dataclasses import dataclass
import hashlib
import json

import torch

from app.ml.field_occupancy import FieldOccupancy, FieldOccupancyEstimator, has_letters_or_digits
from app.ml.htr import HTR, valid_rgb


MODEL_VERSION = "waybill-htr-v1"
SOURCE = "Kansallisarkisto/cyrillic-large-handwritten"
REVISION = "e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f"
ARTIFACT_SHA256 = {
    "config.json": "423e2ff29340bf603fe1f6ee8bc5edebf66b199005b7c6c10f1965bc715657cf",
    "generation_config.json": "207901d8eee195d5abae05bd622a9b71a3f6730993dee565d50ebc7ca6e11edd",
    "processor_config.json": "2579d97d47976cadb63054fe64671008b6979e8f91f9f985eb9e282c29a2ed0b",
    "tokenizer.json": "fc772d6bde5b6d1867ddd610537734dfb389cad414f812b712085c5c1f536ea7",
    "tokenizer_config.json": "896749186a34c26e594a45d03f83b0a1feffd55afa69d258234a4bbaebf08100",
    "model.safetensors": "b90967859aaad80491df4001209adf9a269ca1744a9134c20f3e0182e453da67",
}
GENERATION = {"max_length": 128, "num_beams": 1, "do_sample": False, "use_cache": False}


def verify_bundle(directory):
    metadata = json.loads((directory / "metadata.json").read_bytes())
    expected = {"model_version": MODEL_VERSION, "source": SOURCE, "revision": REVISION, "license": "Apache-2.0",
                "status": "experimental", "precision": "fp16", "device": "cuda", "batch_size": 1,
                "preprocessing": "H3", "attention": "sdpa"}
    if (any(metadata[key] != value for key, value in expected.items())
            or set(metadata["files"]) != ARTIFACT_SHA256.keys()):
        raise ValueError("Unexpected HTR bundle")
    for name, expected_sha in ARTIFACT_SHA256.items():
        path = directory / name
        info = metadata["files"][name]
        if path.stat().st_size != info["size"] or info["sha256"] != expected_sha:
            raise ValueError("Invalid HTR artifact metadata")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
                raise ValueError("Invalid HTR artifact checksum")
    processor = json.loads((directory / "processor_config.json").read_bytes())["image_processor"]
    generation = json.loads((directory / "generation_config.json").read_bytes())
    if metadata["processor"] != processor or any(
        metadata["generation"][k] != v or generation[k] != v for k, v in GENERATION.items()
    ):
        raise ValueError("Unexpected HTR processor or decoding settings")


@dataclass(frozen=True)
class Recognition:
    recognition_id: str
    detection_id: str
    crop_id: str | None
    page_id: str
    class_id: int
    class_name: str
    engine: str
    model_version: str
    raw_text: str | None
    recognition_confidence: None
    score_type: None
    preprocessing_method: str
    occupancy_status: str
    recognition_status: str
    processing_time_ms: float
    warnings: tuple[str, ...]
    requires_manual_review: bool
    occupancy: FieldOccupancy


class TextRecognizer:
    def __init__(self, directory):
        self.backend = None
        self.estimator = FieldOccupancyEstimator()
        try:
            verify_bundle(directory)
        except FileNotFoundError:
            self.status = "model_missing"
            return
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.status = "model_corrupt"
            return
        if not torch.cuda.is_available():
            self.status = "cuda_unavailable"
            return
        try:
            model = HTR(directory)
            if any(model.generation[k] != v for k, v in GENERATION.items()):
                raise ValueError("Unexpected effective generation settings")
            model.move("cuda:0", torch.float16)
        except torch.cuda.OutOfMemoryError:
            self.status = "cuda_oom"
            torch.cuda.empty_cache()
            return
        except ImportError:
            self.status = "runtime_unavailable"
            return
        except (RuntimeError, ValueError, KeyError, OSError, TypeError):
            self.status = "model_load_failed"
            return
        self.backend = model
        self.status = "ready"

    def recognize(self, detection, crop_id, rgb):
        text, elapsed, warnings = None, 0.0, []
        if crop_id is None:
            state = "not_processed"
            warnings.append("crop_unavailable")
        elif not valid_rgb(rgb):
            state = "failed"
            warnings.append("invalid_image")
        elif self.backend is None:
            state = "not_processed"
            warnings.append(self.status)
        else:
            result = self.backend.recognize(rgb, "H3")
            elapsed = result["time_ms"]
            state = "failed"
            if result["status"] in ("ok", "empty"):
                text = result["text"]
                if not text:
                    state = "no_text_returned"
                elif not has_letters_or_digits(text):
                    state = "suspicious_text"
                    warnings.append("text_without_letters_or_digits")
                else:
                    state = "recognized"
                if result["limit_reached"]:
                    warnings.append("generation_limit_reached")
            else:
                warnings.append(result["status"])
        occupancy = self.estimator.estimate(crop_id, text)
        return Recognition(f"recognition:{detection.detection_id}", detection.detection_id, crop_id,
                           detection.page_id, detection.class_id, detection.class_name, SOURCE, MODEL_VERSION,
                           text, None, None, "H3", occupancy.occupancy_status, state, elapsed,
                           tuple(warnings) + occupancy.warnings, True, occupancy)
