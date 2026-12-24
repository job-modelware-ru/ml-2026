import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml

from training.dataset.format import write_json
from training.scripts.additional_detector_review import annotated_predictions, class_evidence, expected_by_side, score_pages
from training.scripts.compare_detector_runs import aggregate, localization
from training.scripts.detector_data import CLASS_NAMES, audit_dataset, development_checksums, write_trainval_config
from training.scripts.report_detector import compare
from training.scripts.train_detector import (COMMON_DISABLED, E2_AUGMENTATION, OFFICIAL_SHA256,
                                              ROOT, load_config, runtime_arguments, source_weights,
                                              verify_e3_probe)


class DetectorConfigurationTests(TestCase):
    def test_preset_and_checkpoint_guards(self):
        baseline = runtime_arguments("e1", "smoke", 1024, 2, 3, 20261202)
        augmented = runtime_arguments("e2", "smoke", 1024, 2, 3, 20261202)
        self.assertEqual(baseline["augmentations"], [])
        self.assertTrue(baseline["amp"])
        self.assertTrue(baseline["pretrained"])
        self.assertEqual({name: augmented[name] for name in E2_AUGMENTATION}, E2_AUGMENTATION)
        self.assertTrue(all(baseline[name] == augmented[name] == 0 for name in COMMON_DISABLED))
        with self.assertRaises(ValueError):
            runtime_arguments("e1", "smoke", 1024, 2, 100, 20261202)
        with self.assertRaises(ValueError):
            runtime_arguments("e1", "probe", 1010, 2, 3, 20261202)
        with self.assertRaises(ValueError):
            load_config("unknown")

    def test_configuration_rejects_unapproved_augmentation(self):
        config = load_config("e1")
        config["mosaic"] = 1
        with patch("training.scripts.train_detector.yaml.safe_load", return_value=config):
            with self.assertRaisesRegex(ValueError, "augmentation policy"):
                load_config("e1")

    def test_explicit_full_mode_keeps_optimization_equal(self):
        baseline = runtime_arguments("e1", "full", 1280, 2, 100, 20261202)
        augmented = runtime_arguments("e2", "full", 1280, 2, 100, 20261202)
        self.assertEqual({key for key, value in baseline.items() if value != augmented[key]},
                         set(E2_AUGMENTATION) | {"name"})
        self.assertEqual((baseline["nbs"], baseline["warmup_epochs"], baseline["patience"]), (2, 0, 20))
        with self.assertRaises(ValueError):
            runtime_arguments("e1", "full", 1024, 2, 100, 20261202)

    def test_e3_configuration_and_gpu_gate(self):
        baseline = runtime_arguments("e2", "full", 1280, 2, 100, 20261202)
        candidate = runtime_arguments("e3", "full", 1536, 2, 100, 20261202)
        self.assertEqual({key for key, value in baseline.items() if value != candidate[key]}, {"imgsz"})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "probe.json"
            sample = {"status": "probe_completed", "experiment": "e3", "imgsz": 1536, "batch": 2,
                      "amp_active": True, "finite_losses": 8, "parameters_changed": True,
                      "optimizer_updates": 8, "nvidia_smi": {"min_free_mib": 1024},
                      "weights": {"sha256": OFFICIAL_SHA256}, "dataset": {"dataset": "waybill-v1"}}
            write_json(path, sample)
            verify_e3_probe(path, sample["weights"], sample["dataset"])
            sample["nvidia_smi"]["min_free_mib"] = 1023
            write_json(path, sample)
            with self.assertRaisesRegex(ValueError, "failed the E3 gate"):
                verify_e3_probe(path, sample["weights"], sample["dataset"])

    def test_page_policy_keeps_known_reverse_exceptions_and_unknown(self):
        allowed = expected_by_side([{"page_type": "back", "fields": [{"class_name": "distance_km"}]}])
        page = {"predictions": [{"class_name": name, "confidence": 0.3}
                                for name in ("doc_date", "vehicle_model", "driver_name")]}
        self.assertEqual([p["unexpected_class"] for p in annotated_predictions(page, 0.25, "back", allowed)],
                         [False, False, True])
        self.assertFalse(any(p["unexpected_class"] for p in annotated_predictions(page, 0.25, "unknown", allowed)))

    def test_warning_only_policy_preserves_matches_and_class_errors_are_visible(self):
        field = {"bbox_xyxy": [1, 1, 10, 10], "class_id": 9, "class_name": "driver_name", "filled": False}
        page = {"fields": [field], "predictions": [
            {"bbox_xyxy": [1, 1, 10, 10], "class_id": 1, "class_name": "vehicle_model", "confidence": 0.4},
            {**field, "confidence": 0.1},
        ]}
        expected = {"front": {"driver_name"}}
        baseline, _ = score_pages([page], [None], 0.05, ["front"], expected)
        warned, _ = score_pages([page], [None], 0.05, ["front"], expected, "B")
        simulated, _ = score_pages([page], [None], 0.05, ["front"], expected, "C")
        self.assertEqual((baseline["tp"], warned["tp"], warned["warnings"]), (1, 1, 1))
        self.assertEqual((simulated["fp"], simulated["removed_in_simulation"]), (0, 1))
        evidence = class_evidence([page], "driver_name")["reference_fields"][0]
        self.assertEqual(evidence["wrong_class_overlaps_iou_ge_0.5"], ["vehicle_model"])

    def test_development_checksum_verification_does_not_open_test(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "checksums.sha256"
            development = [f"file/{i}" for i in range(73)]
            sealed = ["images/test/page.png", "labels/test/page.txt", "ocr/test.jsonl",
                      "page_classification/test.jsonl"]
            manifest.write_text("".join(f"digest  {p}\n" for p in development + sealed), encoding="ascii")
            with patch("training.scripts.detector_data.sha256", return_value="digest") as digest:
                self.assertEqual(development_checksums(root, manifest), 73)
            self.assertEqual([call.args[0] for call in digest.call_args_list],
                             [(root / p).resolve() for p in development])

    def test_validation_scoring_and_localization(self):
        fields = [{"class_id": 0, "class_name": "doc_date", "bbox_xyxy": [1, 1, 9, 9], "filled": False},
                  {"class_id": 1, "class_name": "vehicle_model", "bbox_xyxy": [9, 1, 13, 9], "filled": False}]
        predicted = [{"class_id": 0, "bbox_xyxy": [2, 1, 11, 9], "confidence": 0.4},
                     {"class_id": 1, "bbox_xyxy": [9, 1, 13, 9], "confidence": 0.1}]
        scores = aggregate([{"fields": fields, "predictions": predicted}], 0.25)
        self.assertEqual((scores["tp"], scores["fp"], scores["fn"]), (1, 0, 1))
        matched, _ = compare(fields, predicted)
        loc = localization(fields, matched[0], None)
        self.assertEqual(loc["reference_coverage"], 7/8)
        self.assertTrue(loc["possible_text_clipping"])
        self.assertEqual(loc["neighbor_spill"][0]["class"], "vehicle_model")

    def test_missing_and_untrusted_checkpoints_are_rejected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "yolov8n.pt"
            with self.assertRaisesRegex(ValueError, "missing"):
                source_weights(path)
            path.write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "recorded official"):
                source_weights(path)
            with patch("training.scripts.train_detector.sha256", return_value=OFFICIAL_SHA256):
                record = source_weights(path)
            target = Path(temp) / "training.json"
            write_json(target, {"weights": record, "status": "running"})
            self.assertEqual(json.loads(target.read_bytes())["weights"], record)

    def test_split_yaml_excludes_test_and_preserves_canonical_indices(self):
        schema = json.loads((ROOT / "app/ml/classes.v1.json").read_bytes())
        self.assertEqual(CLASS_NAMES, tuple(row["name"] for row in schema["classes"]))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "train-val.yaml"
            write_trainval_config(directory, path)
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(set(config), {"path", "train", "val", "names"})
            self.assertEqual(config["path"], str(directory.resolve()))
            self.assertEqual(config["names"], dict(enumerate(CLASS_NAMES)))

    def test_dataset_rejects_paths_to_test_or_synthetic_pages(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "waybill-v1"
            root.mkdir()
            config = root / "data.yaml"
            write_trainval_config(root, config)
            with patch("training.scripts.detector_data.verify_checksums"):
                with self.assertRaisesRegex(ValueError, "paths or class order"):
                    audit_dataset(root)
                config.write_text(yaml.safe_dump({"names": dict(enumerate(CLASS_NAMES)),
                                                  "train": "images/train", "val": "images/val",
                                                  "test": "images/test"}), encoding="utf-8")
                rows = [{"split": s, "origin": "synthetic" if i == 0 else "real",
                         "width": 3435, "height": 2409}
                        for s, n in {"train": 30, "val": 2, "test": 2}.items() for i in range(n)]
                with patch("training.scripts.detector_data.read_rows", return_value=rows):
                    with self.assertRaisesRegex(ValueError, "image metadata"):
                        audit_dataset(root)

    def test_report_flags_duplicate_and_missed_boxes(self):
        fields = [{"class_id": 0, "bbox_xyxy": [0, 0, 5, 5]}, {"class_id": 1, "bbox_xyxy": [1, 1, 3, 3]}]
        predicted = [{**fields[0], "confidence": 0.9}, {**fields[0], "confidence": 0.8}]
        matches, misses = compare(fields, predicted)
        self.assertEqual([x["status"] for x in matches], ["matched", "false_positive"])
        self.assertEqual(misses, [1])
