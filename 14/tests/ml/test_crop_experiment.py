from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
from unittest import TestCase

import cv2
import numpy as np

from app.ml.crop_experiment import ExperimentConfig, METHODS, compare_crop, crop_rgb
from app.ml.preprocessing import transform_bbox
from training.scripts.compare_cropping import run_comparison


def sheet(x=200):
    rgb = np.full((400, 600, 3), 255, dtype=np.uint8)
    cv2.rectangle(rgb, (x, 65), (x + 155, 310), (0, 0, 0), 3)
    for y in range(90, 300, 30):
        cv2.line(rgb, (x + 6, y), (x + 148, y), (0, 0, 0), 2)
    return rgb


class CropExperimentTests(TestCase):
    def setUp(self):
        self.config = ExperimentConfig()

    def test_all_methods_on_left_center_and_right(self):
        for x in (20, 200, 410):
            rgb = sheet(x)
            for method in METHODS:
                with self.subTest(x=x, method=method):
                    result = compare_crop(rgb, method, self.config)
                    self.assertEqual(result.status, "applied")
                    left, top, right, bottom = result.bbox
                    self.assertLessEqual(left, x)
                    self.assertLessEqual(top, 65)
                    self.assertGreater(right, x + 155)
                    self.assertGreater(bottom, 310)
                    if method != "baseline":
                        self.assertEqual(result.diagnostics["protected_pixels_outside_result"], 0)

    def test_edge_specks_do_not_force_full_frame_in_combined(self):
        rgb = sheet()
        for x, y in ((1, 1), (598, 1), (1, 398), (598, 398)):
            rgb[y, x] = 0
        self.assertEqual(compare_crop(rgb, "baseline", self.config).status, "no_safe_reduction")
        result = compare_crop(rgb, "combined", self.config)
        self.assertEqual(result.status, "applied")
        self.assertGreaterEqual(result.diagnostics["discarded_gray_speck_pixels"], 4)

    def test_blue_ink_pale_gray_and_edge_stamp_stay_in_every_experimental_crop(self):
        rgb = sheet()
        cv2.line(rgb, (80, 320), (105, 350), (240, 244, 255), 2)
        cv2.line(rgb, (350, 50), (445, 50), (246, 246, 246), 2)
        cv2.circle(rgb, (581, 280), 15, (170, 45, 54), 2)
        protected = ((90, 332), (420, 50), (596, 280))
        for x, y in protected:
            self.assertLess(rgb[y, x].min(), 250)
        for method in tuple(METHODS)[1:]:
            with self.subTest(method=method):
                result = compare_crop(rgb, method, self.config)
                image = crop_rgb(rgb, result.bbox)
                for x, y in protected:
                    x2, y2, _ = result.from_original @ (x, y, 1)
                    self.assertTrue(0 <= x2 < image.shape[1] and 0 <= y2 < image.shape[0])
                    np.testing.assert_array_equal(image[int(y2), int(x2)], rgb[y, x])

    def test_blank_and_full_page_fallback(self):
        blank = np.full((400, 600, 3), 255, dtype=np.uint8)
        border = blank.copy()
        cv2.rectangle(border, (1, 1), (599, 399), (0, 0, 0), 3)
        for rgb in (blank, border):
            for method in METHODS:
                with self.subTest(method=method, full=rgb is border):
                    result = compare_crop(rgb, method, self.config)
                    self.assertNotEqual(result.status, "applied")
                    self.assertEqual(result.bbox, (0, 0, 600, 400))

    def test_rotated_page_geometry_and_bounds(self):
        rgb = np.rot90(sheet()).copy()
        result = compare_crop(rgb, "combined", self.config)
        self.assertEqual(result.status, "applied")
        crop = crop_rgb(rgb, result.bbox)
        transformed = (0, 0, crop.shape[1], crop.shape[0])
        self.assertEqual(transform_bbox(transformed, result.to_original), result.bbox)
        self.assertEqual(transform_bbox(result.bbox, result.from_original), transformed)
        with self.assertRaises(ValueError):
            crop_rgb(rgb, (-1, 0, 10, 10))

    def test_minimum_size_and_configuration(self):
        result = compare_crop(sheet(), "combined", replace(self.config, min_side_fraction=0.80))
        self.assertEqual(result.status, "small_foreground_region")
        self.assertEqual(result.bbox, (0, 0, 600, 400))
        with self.assertRaises(ValueError):
            ExperimentConfig(min_area_fraction=0.96)

    def test_comparison_artifact_includes_all_methods_and_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "processed", root / "experiments" / "cropping"
            source.mkdir()
            image = source / "original.png"
            rgb = sheet()
            rgb[100:120, 210:230] = (20, 70, 180)
            self.assertTrue(cv2.imwrite(str(image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
            png_sha = hashlib.sha256(image.read_bytes()).hexdigest()
            manifest = {
                "original_image_path": "original.png", "original_image_sha256": png_sha,
                "source_document_id": "pdf-synthetic", "page_number": 1, "height": 400, "width": 600,
            }
            manifest_bytes = (json.dumps(manifest) + "\n").encode()
            (source / "manifest.jsonl").write_bytes(manifest_bytes)
            fingerprint = hashlib.sha256(manifest_bytes).hexdigest()
            report_path = source / "processing_report.json"
            report_path.write_text(json.dumps({"manifest_sha256": fingerprint}))
            template = Path("training/scripts/cropping_report_template.html")
            report = run_comparison(source, output, self.config, "../../processed", template)
            payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["page_count"], 1)
            self.assertEqual(set(payload["pages"][0]["results"]), set(METHODS))
            self.assertTrue((output / payload["pages"][0]["results"]["combined"]["image_url"]).is_file())
            html = (output / "index.html").read_text(encoding="utf-8")
            self.assertIn("../../processed/original.png", html)
            self.assertNotIn("__REPORT_DATA__", html)
            self.assertEqual((source / "manifest.jsonl").read_bytes(), manifest_bytes)
            self.assertEqual(hashlib.sha256(image.read_bytes()).hexdigest(), png_sha)
            with self.assertRaises(ValueError):
                run_comparison(source, output, self.config, "../../processed", template)
            self.assertEqual((output / "index.html").read_text(encoding="utf-8"), html)
