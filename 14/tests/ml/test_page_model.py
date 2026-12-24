from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from app.ml.page_classifier import fit_svm
from app.ml.page_model import (DATASET_ID, METADATA_NAME, MODEL_VERSION, SEED, SVM_C, UNKNOWN_THRESHOLD,
                               WEIGHTS_NAME, PageModelError, approved_parameters, load_page_model, model_sha256)
from app.worker.pages import classify_pdf


class PageModelTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write_model(self):
        params = approved_parameters()
        feature_length = params["hog"]["descriptor_size"]
        rows = np.zeros((4, feature_length), dtype=np.float32)
        rows[:, 0] = (-3, -2, 2, 3)
        model = fit_svm(rows, ["back", "back", "front", "front"], SVM_C)
        model.save(str(self.root / WEIGHTS_NAME))
        meta = {"schema_version": 1, "model_version": MODEL_VERSION, "opencv_version": cv2.__version__,
                "dataset_id": DATASET_ID, "seed": SEED, "parameters": params, "training_data": {"split": "train"},
                "model_sha256": model_sha256(self.root / WEIGHTS_NAME)}
        (self.root / METADATA_NAME).write_text(json.dumps(meta), encoding="utf-8")
        return model, rows

    def test_round_trip_accepts_approved_model_and_preserves_predictions(self):
        model, rows = self.write_model()
        loaded = load_page_model(self.root)
        self.assertEqual(loaded.threshold, UNKNOWN_THRESHOLD)
        self.assertEqual(loaded.backend.model_version, MODEL_VERSION)
        np.testing.assert_array_equal(model.predict(rows)[1], loaded.backend.model.predict(rows)[1])

    def test_missing_and_corrupt_weights_have_distinct_statuses(self):
        with self.assertRaisesRegex(PageModelError, "page_model_missing"):
            load_page_model(self.root)
        self.write_model()
        (self.root / WEIGHTS_NAME).write_text("corrupt", encoding="utf-8")
        with self.assertRaisesRegex(PageModelError, "page_model_invalid"):
            load_page_model(self.root)

    def test_wrong_threshold_rejected(self):
        self.write_model()
        path = self.root / METADATA_NAME
        meta = json.loads(path.read_bytes())
        meta["parameters"]["unknown_threshold"] = 0.1
        path.write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(PageModelError, "page_model_invalid"):
            load_page_model(self.root)

    def test_worker_preserves_all_pages_when_model_is_unavailable(self):
        @contextmanager
        def fake_pdf(*_args):
            yield SimpleNamespace(source_sha256="ab" * 32, pages=[None, None])

        with patch("app.worker.pages.validate_pdf", fake_pdf), patch("app.worker.pages.render_pages") as render:
            for status in ("missing", "invalid"):
                if status == "invalid":
                    (self.root / WEIGHTS_NAME).write_text("corrupt", encoding="utf-8")
                result = classify_pdf(self.root / "fixture.pdf", self.root)
                self.assertEqual(result["page_model_status"], status)
                self.assertEqual([page["page_type"] for page in result["pages"]], ["unknown"] * 2)
                self.assertTrue(all(page["warnings"] == (f"page_model_{status}",) for page in result["pages"]))
                self.assertEqual([g["page_ids"][0] for g in result["groups"]],
                                 [page["page_id"] for page in result["pages"]])
                self.assertTrue(all(g["warnings"][0]["code"] == "V011" for g in result["groups"]))
            render.assert_not_called()
