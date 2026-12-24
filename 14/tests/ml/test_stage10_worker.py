from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app.worker.queue_service import JobFailure, Pipeline


class WorkerFailureTests(unittest.TestCase):
    def test_worker_rejects_missing_corrupt_models_and_cuda_unavailable(self):
        source = {"storage_key": "safe", "sha256": "fixture", "page_count": 1}
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(JobFailure) as failure:
                Pipeline().run(source, "attempt")
            self.assertEqual((failure.exception.code, failure.exception.retryable), ("cuda_unavailable", True))
        for field_status, text_status, expected in (("model_missing", "ready", "field_model_missing"),
                                                      ("ready", "model_corrupt", "text_model_corrupt"),
                                                      ("ready", "cuda_oom", "text_cuda_oom")):
            with (
                self.subTest(expected=expected),
                patch("torch.cuda.is_available", return_value=True),
                patch("app.worker.queue_service.checked_file", return_value=Path("fixture")),
                patch("app.worker.queue_service.reserve_space"),
                patch("app.worker.queue_service.load_models", return_value=(
                    SimpleNamespace(status=field_status), SimpleNamespace(status=text_status), None, "ready")),
            ):
                with self.assertRaises(JobFailure) as failure:
                    Pipeline().run(source, "attempt")
                self.assertEqual(failure.exception.code, expected)
