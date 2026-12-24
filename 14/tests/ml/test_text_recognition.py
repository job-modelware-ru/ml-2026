from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from app.ml.field_occupancy import FieldOccupancyEstimator
from app.ml import text_recognition as htr


class TextRecognizerTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((5, 6, 3), dtype=np.uint8)
        self.detection = SimpleNamespace(detection_id="test-detection", page_id="page", class_id=0,
                                         class_name="doc_date", confidence=0.11)

    def test_hash_metadata_and_settings_verification(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            processor = {"size": {"height": 182, "width": 1022}}
            files = {}
            for name in htr.ARTIFACT_SHA256:
                body = {"processor_config.json": {"image_processor": processor},
                        "generation_config.json": htr.GENERATION}.get(name, {})
                data = json.dumps(body).encode()
                (root / name).write_bytes(data)
                files[name] = {"size": len(data), "sha256": sha256(data).hexdigest()}
            metadata = {"model_version": htr.MODEL_VERSION, "source": htr.SOURCE,
                        "revision": htr.REVISION, "license": "Apache-2.0", "status": "experimental",
                        "precision": "fp16", "device": "cuda", "batch_size": 1, "preprocessing": "H3",
                        "attention": "sdpa", "processor": processor, "generation": htr.GENERATION, "files": files}
            path = root / "metadata.json"
            path.write_text(json.dumps(metadata), encoding="utf-8")
            with patch.object(htr, "ARTIFACT_SHA256", {k: v["sha256"] for k, v in files.items()}):
                htr.verify_bundle(root)
                path.write_text(json.dumps({**metadata, "generation": {**htr.GENERATION, "num_beams": 3}}))
                with self.assertRaisesRegex(ValueError, "decoding"):
                    htr.verify_bundle(root)
                path.write_text(json.dumps(metadata))
                (root / "model.safetensors").write_bytes(b"[]")
                self.assertEqual(htr.TextRecognizer(root).status, "model_corrupt")

    def test_load_once_preserve_unicode_candidates_and_separate_confidence(self):
        with (patch.object(htr, "verify_bundle"), patch("torch.cuda.is_available", return_value=True),
              patch.object(htr, "HTR") as loader,
              patch("socket.socket.connect", side_effect=AssertionError("network call"))):
            backend = loader.return_value
            backend.generation = htr.GENERATION
            backend.recognize.return_value = {"text": " Ё 12 ", "status": "ok", "time_ms": 5.0, "limit_reached": False}
            engine = htr.TextRecognizer(Path("."))
            backend.move.assert_called_once_with("cuda:0", torch.float16)
            second = SimpleNamespace(**vars(self.detection))
            second.detection_id = "another-candidate"
            results = [engine.recognize(row, f"crop:{row.detection_id}", self.rgb)
                       for row in (self.detection, second)]
            self.assertEqual(len({result.recognition_id for result in results}), 2)
            self.assertEqual(backend.recognize.call_count, 2)
            loader.assert_called_once()
            stored = json.loads(json.dumps(asdict(results[0]), ensure_ascii=False))
            self.assertEqual(stored["raw_text"], " Ё 12 ")
            self.assertIsNone(stored["recognition_confidence"])
            self.assertTrue(stored["requires_manual_review"])
            self.assertNotIn("confidence", stored)
            self.assertEqual(stored["occupancy_status"], "likely_filled")

    def test_unavailable_missing_crop_and_bad_image(self):
        with TemporaryDirectory() as temp:
            engine = htr.TextRecognizer(Path(temp))
        self.assertEqual(engine.status, "model_missing")
        for crop_id, pixels, status, warning in (
            (None, None, "not_processed", "crop_unavailable"),
            ("crop", None, "failed", "invalid_image"),
            ("crop", self.rgb, "not_processed", "model_missing"),
        ):
            result = engine.recognize(self.detection, crop_id, pixels)
            self.assertEqual(result.recognition_status, status)
            self.assertIn(warning, result.warnings)
            self.assertIsNone(result.raw_text)
            self.assertEqual(result.occupancy_status, "unavailable")

    def test_punctuation_empty_and_cuda_oom_have_distinct_states(self):
        engine = htr.TextRecognizer.__new__(htr.TextRecognizer)
        engine.backend = Mock()
        engine.estimator = FieldOccupancyEstimator()
        for raw, status, recognition, occupancy in (
            ("., —", "ok", "suspicious_text", "uncertain"),
            ("", "empty", "no_text_returned", "uncertain"),
            ("", "cuda_oom", "failed", "unavailable"),
        ):
            engine.backend.recognize.return_value = {"text": raw, "status": status, "time_ms": 5, "limit_reached": False}
            result = engine.recognize(self.detection, "crop", self.rgb)
            self.assertEqual((result.recognition_status, result.occupancy_status), (recognition, occupancy))
            self.assertEqual(result.raw_text, raw if status != "cuda_oom" else None)
