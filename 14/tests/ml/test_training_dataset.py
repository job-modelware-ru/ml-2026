import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from training.dataset.format import validate_lineage, validate_yolo
from training.dataset.splitting import choose_split, groups_for_pages
from training.synthetic.augmentations import project_box
from training.synthetic.field_values import field_values
from training.synthetic.generator import generate, generate_pages
from training.synthetic.rendering import render_page


SCHEMA = json.loads((Path(__file__).resolve().parents[2] / "app/ml/classes.v1.json").read_text(encoding="utf-8"))
NAMES = [item["name"] for item in SCHEMA["classes"]]


def page(document, plate, **extra):
    return {"document": document, "page_type": "front", "review_notes": [],
            "fields": [{"class_name": "vehicle_plate", "transcription": plate,
                        "state": "filled", "text_type": "handwritten"}], **extra}


class RealSplitTests(TestCase):
    def test_grouping_is_transitive_for_matching_plates_and_series(self):
        pages = [page("a", "А123ВС 00"), page("b", "A123BC00"),
                 page("c", "E234EK00"), page("d", "A332AC00")]
        groups = groups_for_pages(pages, [["b", "c"]])
        self.assertEqual({name: {p["document"] for p in members}
                          for name, members in groups.items()}, {"a": {"a", "b", "c"}, "d": {"d"}})
        with self.assertRaises(ValueError):
            choose_split(groups, NAMES, 7)

    def test_split_is_deterministic_and_keeps_groups_intact(self):
        pages = [page(str(i), str(i)) for i in range(7)]
        groups = groups_for_pages(pages, [["0", "1"]])
        first, _ = choose_split(groups, ["vehicle_plate"], 123)
        second, _ = choose_split(groups_for_pages(pages[::-1], [["1", "0"]]), ["vehicle_plate"], 123)
        self.assertEqual(first, second)
        self.assertEqual(sum(map(len, first.values())), len(groups))
        self.assertEqual(set().union(*map(set, first.values())), groups.keys())
        self.assertEqual({p["document"] for p in groups["0"]}, {"0", "1"})

    def test_lineage_and_cross_partition_duplicates_are_rejected(self):
        held = {"sample_id": "original", "document": "pdf-a", "group": "g-a",
                "split": "val", "origin": "real", "image_sha256": "abc"}
        sample = {"sample_id": "derived", "document": "pdf-b", "group": "g-b",
                  "split": "train", "origin": "synthetic", "image_sha256": "def"}
        validate_lineage([held, sample])
        for update in ({"source_document": "pdf-a"}, {"group": "g-a"},
                       {"image_sha256": "abc"}, {"split": "test"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_lineage([held, sample | update])

    def test_yolo_requires_canonical_bounds_class_and_area(self):
        fields = [{"bbox_xyxy": [20, 10, 80, 40], "class_id": 0, "class_name": "doc_date"}]
        self.assertLess(validate_yolo(["0 .25 .25 .3 .3"], fields, 200, 100, NAMES), 1e-10)
        for line in ("10 .25 .25 .3 .3", "0 .25 .25 0 .3", "0 .1 .25 .3 .3",
                     "0 .26 .25 .3 .3", "0 nan .25 .3 .3"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                validate_yolo([line], fields, 200, 100, NAMES)


class SyntheticTests(TestCase):
    def test_generation_is_deterministic_and_covers_all_ids(self):
        first = list(generate_pages(SCHEMA, 9, 1, 1))
        second = list(generate_pages(SCHEMA, 9, 1, 1))
        self.assertEqual({f["class_id"] for _, p in first for f in p["fields"]}, set(range(10)))
        for (im_a, p_a), (im_b, p_b) in zip(first, second, strict=True):
            self.assertTrue(np.array_equal(im_a, im_b))
            self.assertEqual(p_a, p_b)

    def test_rendered_ink_and_empty_slots_match_annotations(self):
        values = field_values(random.Random(4), 4)
        image, fields = render_page(values, "front", dict(zip(NAMES, range(10))), random.Random(5))
        blue_ink = ((image[:, :, 2].astype(int) - image[:, :, 0]) > 25) & (image[:, :, 0] < 145)
        self.assertTrue(blue_ink.any())
        covered = np.zeros(blue_ink.shape, dtype=bool)
        for f in fields:
            x0,y0,x1,y1 = f["bbox_xyxy"]
            if f["text_type"] == "handwritten":
                self.assertTrue(blue_ink[y0:y1, x0:x1].any())
                covered[y0:y1, x0:x1] = True
            if f["class_name"] == "driver_name":
                self.assertEqual((f["state"], f["text_type"], f["transcription"]),
                                 ("empty", "not_applicable", None))
                self.assertTrue((image[y0:y1, x0:x1] > 240).all())
        self.assertFalse((blue_ink & ~covered).any())

    def test_projection_preserves_transformed_corners_and_rejects_clipping(self):
        transform = np.float64([[2, 0, 3], [0, 1, 6], [0, 0, 1]])
        self.assertEqual(project_box((1, 3, 5, 6), transform, 100, 50), [5, 9, 13, 12])
        with self.assertRaises(ValueError):
            project_box((1, 3, 5, 6), transform, 12, 50)

    def test_values_are_consistent_unless_error_is_requested(self):
        for error in (None, "distance_mismatch"):
            values = field_values(random.Random(42), 0, error)
            delta = int(values["odometer_end"]) - int(values["odometer_start"])
            self.assertEqual(int(values["distance_km"])-delta, 10 if error else 0)
            def minutes(value):
                hours, mins = map(int, value.split(":"))
                return hours*60 + mins
            self.assertEqual(minutes(values["return_time"])-minutes(values["departure_time"]),
                             minutes(values["working_hours"]))

    def test_indexes_keep_transcriptions_and_use_train_only(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "pilot"
            generate(output, SCHEMA, seed=42, documents=1, augment_every=1)
            records = [json.loads(line) for line in (output/"ocr/train.jsonl").read_text(
                encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 10)
            self.assertTrue(all(r["transcription"] for r in records))
            self.assertEqual(list((output/"images").iterdir()), [output/"images/train"])
            self.assertTrue((output/"review/index.html").is_file())
