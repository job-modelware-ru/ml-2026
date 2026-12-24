from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from app.ml.detection_postprocessor import postprocess
from app.ml.exceptions import PreparationError
from app.ml.field_cropper import FieldCropper
from app.ml.field_detector import (MODEL_VERSION, DetectionConfig, FieldDetector,
                                  PageDetections, canonical_classes)
from app.ml.page_classifier import PagePrediction
from app.worker.detection import detect_pdf


class FieldDetectionTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.original = np.zeros((100, 200, 3), dtype=np.uint8)
        self.original[4:30, 2:30] = (20, 40, 60)
        self.page = PagePrediction("pdf", "page", 1, "front", "hog_svm", "1")

    def checkpoint(self):
        weights = b"checkpoint fixture"
        (self.directory / "best.pt").write_bytes(weights)
        digest = hashlib.sha256(weights).hexdigest()
        meta = {"model_sha256": digest, "model_version": MODEL_VERSION, "status": "experimental",
                "architecture": "YOLOv8n Detection", "class_names": canonical_classes()}
        (self.directory / "metadata.json").write_text(json.dumps(meta))
        return digest

    def predictor(self, rows):
        prediction = SimpleNamespace(orig_shape=(100, 200),
                                     boxes=SimpleNamespace(data=torch.tensor(rows, dtype=torch.float64)))
        return Mock(task="detect", names=dict(enumerate(canonical_classes())),
                    predict=Mock(return_value=[prediction]))

    def detector(self, rows, config=DetectionConfig()):
        digest = self.checkpoint()
        predictor = self.predictor(rows)
        with (patch("app.ml.field_detector.MODEL_SHA256", digest),
              patch("torch.cuda.is_available", return_value=True),
              patch("ultralytics.settings.update"),
              patch("ultralytics.YOLO", return_value=predictor) as load):
            detector = FieldDetector(self.directory, config)
            self.assertEqual(detector.status, "ready")
            return detector, load

    def test_load_once_and_original_coordinates_and_tiers(self):
        rows = [[2, 4, 30, 30, .15, 0], [3, 5, 28, 28, .01, 0], [50, 50, 51, 51, .005, 1]]
        detector, load = self.detector(rows)
        data = detector.detect(self.original, self.page)
        detector.detect(self.original, self.page)
        self.assertEqual(load.call_count, 1)
        primary, candidate = data.detections
        self.assertEqual((primary.confidence_group, candidate.confidence_group), ("primary", "candidate"))
        self.assertEqual(primary.bbox_xyxy, (2, 4, 30, 30))
        self.assertEqual(primary.bbox_normalized, (.01, .04, .15, .30))
        self.assertEqual((primary.confidence, candidate.confidence), (.15, .01))
        self.assertEqual(detector.model.predict.call_args.kwargs["device"], 0)
        np.testing.assert_array_equal(detector.model.predict.call_args.kwargs["source"], self.original[:, :, ::-1])
        states, _ = postprocess("front", data)
        entry = next(row for row in states if row["class_name"] == "doc_date")
        self.assertEqual(entry["state"], "ambiguous")
        self.assertEqual(len(entry["detection_ids"]), 2)

    def test_missing_corrupt_and_wrong_classes(self):
        self.assertEqual(FieldDetector(self.directory).status, "model_missing")
        digest = self.checkpoint()
        self.assertEqual(FieldDetector(self.directory).status, "model_corrupt")
        invalid = Mock(task="detect", names={0: "wrong"})
        with (patch("app.ml.field_detector.MODEL_SHA256", digest),
              patch("torch.cuda.is_available", return_value=True),
              patch("ultralytics.settings.update"),
              patch("ultralytics.YOLO", return_value=invalid)):
            self.assertEqual(FieldDetector(self.directory).status, "model_corrupt")
        with (patch("app.ml.field_detector.MODEL_SHA256", digest),
              patch("torch.cuda.is_available", return_value=False)):
            self.assertEqual(FieldDetector(self.directory).status, "cuda_unavailable")

    def test_empty_invalid_image_limited_and_oom(self):
        detector, _ = self.detector([])
        self.assertEqual(detector.detect(self.original, self.page).detections, [])
        self.assertEqual(detector.detect(None, self.page).status, "invalid_image")
        limited, _ = self.detector([[2, 4, 30, 30, .2, 0]], DetectionConfig(max_detections=1))
        self.assertEqual(limited.detect(self.original, self.page).warnings, ["detection_limit_reached"])
        limited.model.predict.side_effect = torch.cuda.OutOfMemoryError("CUDA out of memory")
        with patch("torch.cuda.empty_cache"):
            self.assertEqual(limited.detect(self.original, self.page).status, "cuda_oom")

    def test_side_warning_keeps_detection_and_unknown_unrestricted(self):
        detector, _ = self.detector([[2, 4, 30, 30, .2, 9], [2, 4, 30, 30, .2, 0]])
        data = detector.detect(self.original, self.page)
        states, _ = postprocess("back", data)
        self.assertEqual(len(data.detections), 2)
        self.assertEqual(data.detections[0].warnings, ["unexpected_class_for_page_type"])
        self.assertEqual(data.detections[1].warnings, [])
        self.assertEqual(next(row for row in states if row["class_name"] == "distance_km")["warnings"], [])
        other = detector.detect(self.original, self.page)
        states, warnings = postprocess("unknown", other)
        self.assertEqual(warnings, ["unknown_page_type"])
        self.assertEqual(len(states), 2)
        self.assertFalse(any(d.warnings for d in other.detections))

    def test_crop_bounds_and_original_pixels(self):
        detector, _ = self.detector([[0, 0, 30, 30, .3, 0]])
        [detection] = detector.detect(self.original, self.page).detections
        pixels, meta = FieldCropper(.1, .2).crop(self.original, detection)
        self.assertEqual(meta.detection_bbox_xyxy, (0, 0, 30, 30))
        self.assertEqual(meta.crop_bbox_xyxy, (0, 0, 33, 36))
        np.testing.assert_array_equal(pixels, self.original[:36, :33])
        self.assertFalse(np.shares_memory(pixels, self.original))
        detection.bbox_xyxy = (0, 0, 0, 30)
        with self.assertRaises(ValueError):
            FieldCropper().crop(self.original, detection)

    def test_render_failures_keep_all_pages_and_serialize(self):
        @contextmanager
        def fake_pdf(*_):
            item = SimpleNamespace(width=200, height=100)
            yield SimpleNamespace(source_sha256="ab" * 32, pages=[item, item])

        with (patch("app.worker.detection.validate_pdf", fake_pdf),
              patch("app.worker.detection.render_page", side_effect=PreparationError("render_error")),
              patch("torch.cuda.is_available", return_value=False)):
            output = self.directory / "result"
            result = detect_pdf(self.directory / "document.pdf", self.directory, self.directory, output)
            self.assertEqual(len(result["pages"]), 2)
            self.assertEqual(len(result["groups"]), 2)
            self.assertEqual([page["detector_status"] for page in result["pages"]], ["render_error"] * 2)
            stored = json.loads((output / "result.json").read_bytes())
            self.assertEqual(stored["field_model_status"], "model_missing")
            self.assertTrue(stored["manual_review_required"])
