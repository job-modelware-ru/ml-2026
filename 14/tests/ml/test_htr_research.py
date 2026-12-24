from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from training.dataset.format import sha256, write_json
from training.scripts import htr_research as htr
from training.scripts.ocr_metrics import aggregate


class HTRResearchTests(unittest.TestCase):
    def test_integrity_checks_revision_architecture_and_weight_digest(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in htr.MODEL_FILES:
                (root / name).write_bytes(b"fixture")
            write_json(root / "config.json", {"model_type": "vision-encoder-decoder",
                                             "encoder": {"model_type": "dinov2"},
                                             "decoder": {"model_type": "roberta"}})
            manifest = {
                "repo": htr.MODEL, "revision": htr.REVISION,
                "files": {name: {"size": (root / name).stat().st_size, "sha256": sha256(root / name)}
                          for name in htr.MODEL_FILES}}
            write_json(root / "checksums.json", manifest)
            with self.assertRaisesRegex(ValueError, "published digest"):
                htr.verify_bundle(root)
            with patch.object(htr, "WEIGHT_SHA256", sha256(root / "model.safetensors")):
                self.assertEqual(htr.verify_bundle(root), manifest)
                (root / "model.safetensors").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    htr.verify_bundle(root)

    def test_rgb_preprocessing_and_letterbox_preserve_aspect(self):
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        for mode in htr.MODES:
            output = np.array(htr.prepare(rgb, mode))
            self.assertEqual(output.shape, (182, 1022, 3) if mode == "H1" else (100, 100, 3))
        canvas = np.array(htr.prepare(rgb, "H1"))
        y, x = np.where(canvas[:, :, 0] == 0)
        self.assertEqual((np.ptp(x)+1, np.ptp(y)+1), (182, 182))
        self.assertTrue((canvas[:, 0] == 255).all())
        with self.assertRaises(ValueError):
            htr.prepare(np.empty((0, 3, 3), dtype=np.uint8), "H0")

    def test_decode_without_network_preserves_spaces_and_empty_output(self):
        engine = htr.HTR.__new__(htr.HTR)
        engine.processor = Mock(return_value=SimpleNamespace(pixel_values=torch.zeros(1, 3, 182, 1022)))
        engine.model = Mock()
        engine.model.generate.return_value = torch.tensor([[1, 2]])
        engine.tokenizer = Mock()
        engine.tokenizer.decode.return_value = " А  9 "
        engine.generation = {"max_length": 128}
        engine.device = torch.device("cpu")
        engine.dtype = torch.float32
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        with patch("socket.socket.connect", side_effect=AssertionError("network call")):
            result = engine.recognize(image, "H0")
            self.assertEqual(result["text"], " А  9 ")
            self.assertEqual(result["status"], "ok")
            engine.tokenizer.decode.assert_called_with([1, 2], skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)
            engine.tokenizer.decode.return_value = ""
            self.assertEqual(engine.recognize(image, "H1")["status"], "empty")
            self.assertEqual(engine.recognize(None, "H0")["status"], "invalid_image")
            engine.model.generate.side_effect = torch.cuda.OutOfMemoryError("test")
            self.assertEqual(engine.recognize(image, "H0")["status"], "cuda_oom")
        self.assertEqual(aggregate([htr.prediction(result, " А  8 ")])["cer"], 1/6)

    def test_test_paths_split_and_escape_are_denied(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(htr.checked_crop(root, "val", "reference/val/item.png", "reference"),
                             root / "reference/val/item.png")
            for split, path in (("test", "reference/test/a.png"), ("val", "reference/test/a.png"),
                                ("train", "reference/train/../../private.png")):
                with self.assertRaises(ValueError):
                    htr.checked_crop(root, split, path, "reference")
        with self.assertRaisesRegex(ValueError, "Train and Validation"):
            htr.validate_detector_replay({k: [{"split": "test", "detections": {}}]
                                          for k in ("0,0", "0.04,0.08", "0.08,0.15")})
