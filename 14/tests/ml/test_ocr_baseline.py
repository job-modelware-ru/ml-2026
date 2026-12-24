import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from training.dataset.format import sha256
from training.scripts.ocr_baseline import (EasyOCRExperiment, alphabets, exact_crop, image_rgb, prediction, preprocess,
                                           reference_crops, save_image)
from training.scripts.ocr_metrics import aggregate, edits, score


class OCRMetricsTests(unittest.TestCase):
    def test_micro_cer_wer_and_exact_match(self):
        rows = [prediction({"text": result, "status": "ok"}, ref)
                for ref, result in [("два слова", "два"), ("ёж", "еж"), ("6", "6")]]
        result = aggregate(rows)
        self.assertEqual(result["characters"], 12)
        self.assertEqual(result["cer"], 7/12)
        self.assertEqual(result["wer"], 2/4)
        self.assertEqual(result["exact_match"], 1/3)
        self.assertEqual(edits("аб", "абв")["insertions"], 1)

    def test_empty_and_missed_fields(self):
        rows = [prediction({"text": text, "status": status}, reference) for text, status, reference in (
            ("", "empty", ""), ("9", "ok", None), ("", "missing", None), ("", "missing", "123"))]
        result = aggregate(rows)
        self.assertEqual(result["cer"], 1)
        self.assertEqual(result["filled_no_text"], 1)
        self.assertEqual(result["empty_accuracy"], 1/3)
        self.assertEqual(result["all_exact_match"], 1/4)
        self.assertEqual(result["empty_with_text"], 1)
        self.assertIsNone(aggregate(rows[:3])["cer"])
        self.assertIsNone(aggregate(rows[:3])["exact_match"])
        self.assertTrue(score(" А ", " А ")["exact"])
        self.assertFalse(score(" А ", "А")["exact"])


class OCRExperimentTests(unittest.TestCase):
    def test_allowlist_uses_only_configured_class_and_train_symbols(self):
        samples = [{"split": "train", "class_name": "doc_date", "transcription": "3/."},
                   {"split": "val", "class_name": "doc_date", "transcription": "8"}]
        self.assertEqual(alphabets(samples, "038/", {"doc_date": "0"}), {"doc_date": "/03"})
        with self.assertRaises(ValueError):
            alphabets(samples, "0", {"unknown": "0"})

    def test_crop_rounding_rgb_and_metadata_are_reproducible(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            original = np.arange(60, dtype=np.uint8).reshape((4, 5, 3))
            save_image(root / "images/train/example.png", original)
            bbox = [1.2, 0.1, 4.0, 3.2]
            row = {"sample_id": "page", "image": "images/train/example.png", "split": "train", "document": "pdf",
                   "fields": [{"bbox_xyxy": bbox, "transcription": " Ё 12 ", "state": "filled",
                               "class_id": 0, "class_name": "doc_date", "text_type": "handwritten"}]}
            outputs = [root / "out0", root / "out1"]
            for output in outputs:
                output.mkdir()
                sample, = reference_crops(root, output, [row])
                persisted = json.loads((output / "reference.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(persisted["transcription"], " Ё 12 ")
                self.assertEqual(persisted["crop_bbox_xyxy"], [1, 0, 4, 4])
                self.assertEqual(persisted["dpi"], 300)
                self.assertEqual(persisted["sha256"], sha256(output / sample["crop_path"]))
                np.testing.assert_array_equal(image_rgb(output / sample["crop_path"]), original[:, 1:4])
            self.assertEqual(sha256(outputs[0]/"reference.jsonl"), sha256(outputs[1]/"reference.jsonl"))
            with self.assertRaises(ValueError):
                exact_crop(original, (-1, 0, 2, 2))
            with self.assertRaises(ValueError):
                image_rgb(root / "invalid.png")

    def test_test_partition_is_rejected_before_io(self):
        with self.assertRaisesRegex(ValueError, "Only Train and Validation"):
            reference_crops(Path("invalid"), Path("invalid"), [{"split": "test"}])
        with self.assertRaisesRegex(ValueError, "Unexpected image path"):
            reference_crops(Path("invalid"), Path("invalid"), [{"split": "train", "image": "images/test/a.png"}])

    def test_missing_weights_cannot_trigger_download(self):
        with TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                EasyOCRExperiment(Path(empty))

    def test_invalid_images_blank_output_and_engine_errors(self):
        recognizer = EasyOCRExperiment.__new__(EasyOCRExperiment)
        recognizer.reader = Mock()
        self.assertEqual(recognizer.recognize(None, "recognize")["status"], "invalid_image")
        blank = np.full((20, 20, 3), 255, dtype=np.uint8)
        self.assertEqual(recognizer.recognize(blank, "readtext")["status"], "empty")
        recognizer.reader.readtext.assert_not_called()
        blank[5, 5] = [255, 0, 0]
        recognizer.reader.readtext.return_value = []
        self.assertEqual(recognizer.recognize(blank, "readtext")["status"], "empty")
        np.testing.assert_array_equal(recognizer.reader.readtext.call_args.args[0][5, 5], [0, 0, 255])
        recognizer.reader.recognize.side_effect = RuntimeError("unavailable")
        self.assertEqual(recognizer.recognize(preprocess(blank, "P1"), "recognize")["status"], "error")
