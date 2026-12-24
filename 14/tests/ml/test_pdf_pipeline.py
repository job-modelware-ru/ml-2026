from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf

from app.ml.dataset import prepare_dataset
from app.ml.dataset_inspection import inspect_processed, inspect_sources
from app.ml.document_cropper import document_crop
from app.ml.exceptions import PreparationError
from app.ml.pdf_renderer import render_pages
from app.ml.pdf_validator import quiet_pdf_diagnostics, validate_pdf
from app.ml.preparation_config import CropConfig, ImageConfig, PdfLimits, PreparationConfig
from app.ml.preprocessing import (
    adaptive_threshold, clahe, correct_skew, denoise, estimate_skew, grayscale, otsu,
    prepare_variant, resize_proportional, transform_bbox,
)


def make_pdf(path, rotations=(0,), *, encryption=None, embedded=False, text=False):
    with pymupdf.open() as document:
        for index, rotation in enumerate(rotations):
            page = document.new_page(width=200, height=300)
            x = 20 if index % 2 == 0 else 110
            page.draw_rect((x, 40, x + 65, 225), color=(0, 0, 0), width=2)
            page.draw_rect((x + 5, 65, x + 30, 95), fill=(1, 0, 0), color=None)
            if embedded:
                image = np.full((14, 21, 3), 127, dtype=np.uint8)
                encoded = cv2.imencode(".png", image)[1].tobytes()
                page.insert_image((x + 5, 120, x + 40, 145), stream=encoded)
            if text:
                page.insert_text((x + 5, 170), "SYNTHETIC", fontsize=8)
            page.set_rotation(rotation)
        document.save(path, **(encryption or {}))


def empty_pdf():
    content = b"%PDF-1.4\n"
    offsets = []
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [ ] /Count 0 >>"]
    for number, body in enumerate(objects, 1):
        offsets.append(len(content))
        content += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(content)
    content += b"xref\n0 3\n0000000000 65535 f \n"
    content += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    return content + f"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


class DatasetTestCase(TestCase):
    def setUp(self):
        quiet_pdf_diagnostics()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "raw"
        self.output = self.root / "processed"
        self.source.mkdir()
        self.config = PreparationConfig(pdf=PdfLimits(dpi=72), crop=CropConfig(enabled=True))

    def manifest(self):
        return [json.loads(row) for row in (self.output / "manifest.jsonl").read_text().splitlines()]


class PdfTests(DatasetTestCase):
    def assert_rejection(self, path, code, limits=None):
        with self.assertRaises(PreparationError) as caught:
            with validate_pdf(path, limits or self.config.pdf):
                pass
        self.assertEqual(caught.exception.code, code)

    def test_one_page_rgb_png(self):
        path = self.source / "single.pdf"
        make_pdf(path)
        with validate_pdf(path, self.config.pdf) as pdf:
            (rendered,) = render_pages(pdf)
            self.assertEqual(rendered.rgb.shape, (300, 200, 3))
            self.assertEqual(rendered.rgb[75, 35].tolist(), [255, 0, 0])
            png = self.root / "page.png"
            rendered.save_png(png)
            self.assertEqual(cv2.imread(str(png))[75, 35].tolist(), [0, 0, 255])

    def test_multipage_rotation_and_dpi(self):
        path = self.source / "rotated.pdf"
        make_pdf(path, (0, 90, 270))
        with validate_pdf(path, replace(self.config.pdf, dpi=144)) as pdf:
            self.assertEqual(
                [(page.number, page.geometry.rotation, page.rgb.shape) for page in render_pages(pdf)],
                [(1, 0, (600, 400, 3)), (2, 90, (400, 600, 3)), (3, 270, (400, 600, 3))],
            )

    def test_corrupted_pdf_and_false_extension(self):
        fake = self.source / "fake.pdf"
        fake.write_bytes(b"not an actual PDF")
        self.assert_rejection(fake, "not_pdf")
        fake.write_bytes(b"%PDF-1.7\nbroken")
        self.assert_rejection(fake, "invalid_pdf")
        make_pdf(fake)
        original = fake.read_bytes()
        fake.write_bytes(original[:original.index(b"\nxref")])
        self.assert_rejection(fake, "damaged_pdf")

    def test_empty_files_and_missing_path(self):
        path = self.source / "empty.pdf"
        self.assert_rejection(path, "file_not_found")
        path.touch()
        self.assert_rejection(path, "empty_file")
        path.write_bytes(empty_pdf())
        self.assert_rejection(path, "empty_document")

    def test_encrypted_pdf_with_and_without_user_password(self):
        for password in ("test", ""):
            with self.subTest(password_present=bool(password)):
                path = self.source / "encrypted.pdf"
                make_pdf(path, encryption={"encryption": pymupdf.PDF_ENCRYPT_AES_256,
                                           "owner_pw": "fixture-owner", "user_pw": password})
                self.assert_rejection(path, "encrypted_pdf")

    def test_rejects_all_limits_before_calling_renderer(self):
        path = self.source / "large.pdf"
        make_pdf(path, (0, 90))
        with patch.object(pymupdf.Page, "get_pixmap", side_effect=AssertionError):
            for limits, code in (
                (replace(self.config.pdf, max_file_bytes=1), "file_size_limit"),
                (replace(self.config.pdf, max_pages=1), "page_count_limit"),
                (replace(self.config.pdf, max_page_pixels=59_999), "page_pixel_limit"),
            ):
                self.assert_rejection(path, code, limits)


class ImageTests(TestCase):
    def test_crop_in_three_parts_and_colored_marks(self):
        for x in (20, 200, 375):
            with self.subTest(x=x):
                image = np.full((400, 600, 3), 255, dtype=np.uint8)
                cv2.rectangle(image, (x, 80), (x + 150, 300), (0, 0, 0), 2)
                mark_x = max(x - 12, 0)
                image[60:68, mark_x:mark_x + 6] = [255, 235, 235]
                result = document_crop(image, CropConfig(enabled=True))
                self.assertTrue(result.applied)
                left, top, right, bottom = result.bbox
                self.assertLessEqual(left, mark_x)
                self.assertLessEqual(top, 60)
                self.assertGreater(right, x + 150)
                self.assertGreater(bottom, 300)

    def test_crop_fallback_on_sparse_and_ambiguous_pages(self):
        blank = np.full((300, 500, 3), 255, dtype=np.uint8)
        sparse = blank.copy()
        cv2.circle(sparse, (250, 150), 7, (255, 0, 0), -1)
        full = blank.copy()
        cv2.rectangle(full, (0, 0), (499, 299), (0, 0, 0), 3)
        for image in (blank, sparse, full, np.zeros_like(blank)):
            result = document_crop(image, CropConfig(enabled=True))
            self.assertFalse(result.applied)
            self.assertEqual(result.bbox, (0, 0, 500, 300))

    def test_independent_ops_and_inverse_geometry(self):
        image = np.full((120, 220, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (50, 20), (120, 80), (10, 40, 100), 2)
        for output in (grayscale(image), clahe(image), otsu(image), adaptive_threshold(image)):
            self.assertEqual(output.shape, (120, 220))
        self.assertEqual(denoise(image).shape, image.shape)
        box = (21, 18, 123, 108)
        resized, mapping = resize_proportional(image, 110)
        self.assertEqual(resized.shape, (60, 110, 3))
        np.testing.assert_allclose(transform_bbox(transform_bbox(box, mapping), np.linalg.inv(mapping)), box)
        _, rotation = correct_skew(image, 7, 100_000)
        points = np.array([[10., 10., 1.], [50., 70., 1.]])
        np.testing.assert_allclose(points @ rotation.T @ np.linalg.inv(rotation).T, points)

    def test_skew_estimation_and_correction(self):
        gray = np.full((400, 600), 255, dtype=np.uint8)
        for y in range(60, 300, 40):
            cv2.line(gray, (50, y), (550, y + 44), 0, 2)
        angle = estimate_skew(gray)
        self.assertAlmostEqual(angle, 5, delta=0.8)
        corrected, _, warnings = prepare_variant(gray, ImageConfig(deskew=True), 400_000)
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(estimate_skew(corrected), 0, delta=0.7)


class BatchTests(DatasetTestCase):
    def test_metadata_duplicates_reuse_and_source_integrity(self):
        source = self.source / "private-name.pdf"
        make_pdf(source, (0, 90))
        original = source.read_bytes()
        nested = self.source / "nested"
        nested.mkdir()
        (nested / "duplicate.PDF").write_bytes(original)
        (self.source / "broken.pdf").write_bytes(b"bad")
        report = prepare_dataset(self.source, self.output, self.config)
        self.assertEqual(
            [report[key] for key in ("input_files", "unique_documents", "duplicates", "errors",
                                    "prepared_documents", "pages", "cropped_pages")],
            [3, 2, 1, 1, 1, 2, 2],
        )
        manifest = self.manifest()
        for number, row in enumerate(manifest, 1):
            self.assertEqual(row["source_sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(row["page_number"], number)
            self.assertEqual(row["page_count"], 2)
            self.assertEqual(row["page_type"], "unknown")
            self.assertEqual(row["rotation"], [0, 90][number - 1])
            png = (self.output / row["original_image_path"]).read_bytes()
            self.assertEqual(row["original_image_sha256"], hashlib.sha256(png).hexdigest())
            box = row["crop_bbox"]
            mapping = row["coordinate_transform"]["cropped"]
            np.testing.assert_allclose(transform_bbox(box, mapping["from_original"]),
                                       (0, 0, box[2] - box[0], box[3] - box[1]))
            np.testing.assert_allclose(
                transform_bbox((0, 0, box[2] - box[0], box[3] - box[1]), mapping["to_original"]), box
            )
            self.assertEqual(row["quality_metrics"]["pixel_count"], 60_000)
        self.assertNotIn("private-name", (self.output / "manifest.jsonl").read_text())
        self.assertNotIn("broken.pdf", (self.output / "processing_report.json").read_text())
        with patch("app.ml.dataset.render_pages", side_effect=AssertionError):
            self.assertEqual(prepare_dataset(self.source, self.output, self.config)["cached_documents"], 1)
        self.assertEqual(self.manifest(), manifest)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual((nested / "duplicate.PDF").read_bytes(), original)

    def test_configuration_change_overwrite_and_repair(self):
        make_pdf(self.source / "one.pdf")
        prepare_dataset(self.source, self.output, self.config)
        before = self.manifest()[0]
        changed = replace(self.config, pdf=replace(self.config.pdf, dpi=144),
                          image=ImageConfig(grayscale=True, max_dimension=100))
        self.assertEqual(prepare_dataset(self.source, self.output, changed)["prepared_documents"], 1)
        after = self.manifest()[0]
        self.assertNotEqual(before["processing_config_hash"], after["processing_config_hash"])
        self.assertNotEqual(before["original_image_path"], after["original_image_path"])
        self.assertEqual((after["width"], after["height"]), (400, 600))
        self.assertEqual(max(after["preprocessed_image_size"]), 100)
        self.assertEqual(prepare_dataset(self.source, self.output, changed, overwrite=True)
                         ["prepared_documents"], 1)
        self.assertEqual(self.manifest(), [after])
        (self.output / after["original_image_path"]).write_bytes(b"corrupted output")
        self.assertEqual(prepare_dataset(self.source, self.output, changed)["prepared_documents"], 1)
        self.assertEqual(self.manifest(), [after])

    def test_failed_render_and_interrupted_publish_recover(self):
        make_pdf(self.source / "one.pdf", (0, 90))
        with patch("app.ml.dataset._page_record", side_effect=PreparationError("render_error")):
            failed = prepare_dataset(self.source, self.output, self.config)
        self.assertEqual(failed["errors"], 1)
        self.assertEqual(self.manifest(), [])
        self.assertEqual(prepare_dataset(self.source, self.output, self.config)["pages"], 2)
        snapshot = self.manifest()
        target = (self.output / snapshot[0]["original_image_path"]).parent.parent
        target.rename(target.parent / f".previous-{target.name}")
        abandoned = target.parent / f".work-{target.name}-interrupted"
        abandoned.mkdir()
        (abandoned / "partial.png").write_bytes(b"partial")
        self.assertEqual(prepare_dataset(self.source, self.output, self.config)["cached_documents"], 1)
        self.assertEqual(self.manifest(), snapshot)
        self.assertFalse(abandoned.exists())

    def test_dry_run_and_inspection(self):
        make_pdf(self.source / "sample.pdf", (0, 90), embedded=True, text=True)
        preview = prepare_dataset(self.source, self.output, self.config, dry_run=True)
        self.assertEqual((preview["validated_documents"], preview["pages"]), (1, 2))
        self.assertFalse(self.output.exists())
        sources = inspect_sources(self.source, self.config.pdf)
        self.assertEqual(sources["embedded_image_occurrences"], 2)
        self.assertEqual(sources["embedded_image_characteristics"][0]["width"], 21)
        self.assertEqual(sources["pages_with_text_layer"], 2)
        self.assertEqual(sources["orientations"], {"portrait": 1, "landscape": 1})
        prepare_dataset(self.source, self.output, self.config)
        processed = inspect_processed(self.output)
        self.assertEqual(processed["image_sizes_px"], {"200x300": 1, "300x200": 1})
        self.assertGreater(processed["active_image_bytes"], 0)

    def test_output_must_not_overlap_sources(self):
        with self.assertRaisesRegex(PreparationError, "overlapping_input_and_output"):
            prepare_dataset(self.source, self.source / "child", self.config, dry_run=True)
