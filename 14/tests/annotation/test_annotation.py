from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from xml.etree import ElementTree as ET

from training.annotation.cli import private_output
from training.annotation.geometry import axis_aligned_rectangle
from training.annotation.qa import fixture_annotation, synthetic_png
from training.annotation.validation import validate_tasks, write_export, yolo_line
from training.annotation.workflow import WorkflowError, label_config, load_schema, stable_key, stage_pages


class AnnotationTests(TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.media = self.root / "originals"
        self.media.mkdir()
        self.schema = load_schema()
        sha = hashlib.sha256(b"synthetic pdf").hexdigest()
        self.key = stable_key(sha, 1)
        self.png = synthetic_png()
        (self.media / f"{self.key}.png").write_bytes(self.png)
        self.task = {
            "id": 4,
            "data": {
                "task_key": self.key, "source_document_id": "pdf-synthetic", "source_sha256": sha,
                "page_number": 1, "page_count": 1, "annotation_schema_version": 1,
                "image_width": 200, "image_height": 100, "image_sha256": hashlib.sha256(self.png).hexdigest(),
                "image": f"/data/local-files/?d=originals/{self.key}.png",
            },
            "annotations": [{"id": 1, "result": fixture_annotation()}],
        }

    def check_codes(self, task):
        pages, issues = validate_tasks([task], self.schema, self.media)
        return pages[0]["status"], {issue["code"]: issue["severity"] for issue in issues}

    def test_xml_schema_order_and_region_bindings(self):
        root = ET.fromstring(label_config(self.schema))
        self.assertEqual([label.get("value") for label in root.findall("RectangleLabels/Label")],
                         [item["name"] for item in self.schema["classes"]])
        for name in ("field_state", "text_type", "transcription"):
            self.assertEqual(root.find(f"*[@name='{name}']").get("perRegion"), "true")
            self.assertEqual(root.find(f"*[@name='{name}']").get("toName"), "image")

    def test_valid_box_and_empty_region(self):
        pages, issues = validate_tasks([self.task], self.schema, self.media)
        self.assertEqual(issues, [])
        self.assertEqual(pages[0]["status"], "annotated")
        filled, empty = pages[0]["annotation"]["fields"]
        self.assertEqual(filled["bbox_xyxy"], [20, 20, 80, 60])
        self.assertEqual(yolo_line(filled, 200, 100), "2 0.25000000 0.40000000 0.30000000 0.40000000")
        self.assertEqual(empty["class_id"], 0)
        self.assertIsNone(empty["transcription"])

    def test_axis_alignment_keeps_linked_attributes_in_canonical_export(self):
        baseline, _ = validate_tasks([self.task], self.schema, self.media)
        task = deepcopy(self.task)
        results = task["annotations"][0]["result"]
        index = next(i for i, result in enumerate(results) if result["from_name"] == "field")
        results[index]["value"]["rotation"] = 5
        results[index] = axis_aligned_rectangle(results[index], 200, 100)
        pages, issues = validate_tasks([task], self.schema, self.media)
        self.assertEqual(issues, [])
        before, other = baseline[0]["annotation"]["fields"]
        corrected, untouched = pages[0]["annotation"]["fields"]
        self.assertEqual(untouched, other)
        self.assertNotEqual(corrected["bbox_xyxy"], before["bbox_xyxy"])
        self.assertEqual({key: value for key, value in corrected.items() if key != "bbox_xyxy"},
                         {key: value for key, value in before.items() if key != "bbox_xyxy"})

    def test_unknown_class_bounds_dimensions_and_missing_bbox(self):
        task = deepcopy(self.task)
        results = task["annotations"][0]["result"]
        results[1]["value"]["rectanglelabels"] = ["unsupported"]
        results[1]["value"]["x"] = 95
        results[1]["original_width"] = 1
        del results[5]["value"]["height"]
        status, codes = self.check_codes(task)
        self.assertEqual(status, "invalid")
        self.assertTrue({"unknown_class", "bbox_out_of_bounds", "inconsistent_image_dimensions",
                         "invalid_bbox"} <= codes.keys())

    def test_missing_page_transcriptions_and_duplicate_boxes(self):
        task = deepcopy(self.task)
        results = task["annotations"][0]["result"]
        results.pop(0)
        results.pop(3)
        results.append({"id": "empty", "from_name": "transcription", "to_name": "image",
                        "type": "textarea", "value": {"text": ["invalid"]}})
        extra_box = deepcopy(results[0])
        extra_box["id"] = "duplicate"
        results.append(extra_box)
        status, codes = self.check_codes(task)
        self.assertEqual(status, "invalid")
        self.assertTrue({"missing_or_invalid_page_type", "missing_filled_transcription",
                         "unexpected_empty_transcription", "duplicate_class_bbox"} <= codes.keys())

    def test_conflicts_and_unannotated_warnings(self):
        task = deepcopy(self.task)
        different = deepcopy(task["annotations"][0])
        different["id"] = 2
        different["result"][0]["value"]["choices"] = ["back"]
        task["annotations"].append(different)
        self.assertEqual(self.check_codes(task)[1]["conflicting_annotations"], "error")
        task["annotations"] = []
        self.assertEqual(self.check_codes(task), ("unannotated", {"unannotated_page": "warning"}))

    def test_export_preserves_raw_and_excludes_invalid_or_unannotated_pages(self):
        raw = json.dumps([self.task]).encode()
        output = self.root / "export"
        report = write_export(output, raw, [self.task], self.schema, self.media)
        self.assertEqual((output / "label-studio.json").read_bytes(), raw)
        self.assertEqual(report["exported_pages"], 1)
        self.assertEqual(len((output / "yolo" / f"{self.key}.txt").read_text().splitlines()), 2)
        task = deepcopy(self.task)
        task["annotations"][0]["result"][1]["value"]["height"] = -1
        invalid = self.root / "invalid"
        self.assertEqual(write_export(invalid, b"[]", [task], self.schema, self.media)["exported_pages"], 0)
        self.assertEqual(list((invalid / "yolo").iterdir()), [])

    def test_import_metadata_and_png_integrity(self):
        source = self.root / "processed"
        source.mkdir()
        (source / "source.png").write_bytes(self.png)
        data = self.task["data"]
        manifest = {"source_document_id": data["source_document_id"], "source_sha256": data["source_sha256"],
                    "page_number": 1, "page_count": 1, "width": 200, "height": 100,
                    "original_image_path": "source.png", "original_image_sha256": data["image_sha256"]}
        raw = (json.dumps(manifest) + "\n").encode()
        (source / "manifest.jsonl").write_bytes(raw)
        (source / "processing_report.json").write_text(json.dumps({
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        }))
        first = stage_pages(source, self.media, self.schema)
        self.assertEqual(first, {self.key: data})
        self.assertEqual(stage_pages(source, self.media, self.schema), first)
        self.assertEqual((source / "source.png").read_bytes(), self.png)

    def test_sensitive_outputs_cannot_enter_served_media(self):
        private = self.root / "exports" / "result"
        self.assertEqual(private_output(private, self.root), private)
        for path in (self.media / "result", self.root / "synthetic" / "result", self.root.parent):
            with self.assertRaises(WorkflowError):
                private_output(path, self.root)
