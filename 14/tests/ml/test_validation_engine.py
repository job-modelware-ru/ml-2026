from copy import deepcopy
from datetime import date
import unittest

from app.ml.field_detector import canonical_classes
from app.ml.normalization import NormalizationEngine
from app.ml.validation import load_config
from app.worker.validation import build_validated, encode


SOURCE = "pdf-" + "0"*64
WAYBILL = SOURCE + ":1"
CLASSES = canonical_classes()


def recognition(name, text, id_="det", status="recognized"):
    return {"class_id": CLASSES.index(name), "class_name": name, "raw_text": text, "detection_id": id_,
            "recognition_id": "rec:"+id_, "recognition_status": status, "model_version": "test-htr",
            "recognition_confidence": None, "occupancy_status": "likely_filled"}


def fixture(front=(), back=(), grouping="complete", warnings=()):
    pages = []
    for role, pairs in (("front", front), ("back", back)):
        ds, rs = [], []
        for i, (name, value, *optional) in enumerate(pairs):
            id_ = f"{role}-{i}"
            r = recognition(name, value, id_, optional[1] if len(optional) > 1 else "recognized")
            r.update(page_id=role, crop_id=None)
            ds.append({"class_id": r["class_id"], "class_name": name, "detection_id": id_,
                       "page_id": role, "source_document_id": SOURCE, "bbox_xyxy": [1, 2, 3, 4],
                       "confidence_group": optional[0] if optional else "primary", "confidence": 0.3})
            rs.append(r)
        pages.append({"classification": {"source_document_id": SOURCE, "page_type": role, "page_id": role,
                                         "model_version": "test-page-model"},
                      "detector_status": "ready", "detections": ds, "recognitions": rs, "crops": []})
    return {"source_document_id": SOURCE, "pages": pages,
            "groups": [{"source_document_id": SOURCE, "waybill_id": WAYBILL, "page_ids": ["front", "back"],
                        "grouping_status": grouping, "warnings": warnings}],
            "page_model_status": "ready", "field_model_status": "ready", "text_model_status": "ready",
            "model_version": "test-detector", "processing_time_ms": 1.0}


class NormalizationTests(unittest.TestCase):
    def setUp(self):
        self.engine = NormalizationEngine()

    def test_normalizes_all_ten_classes_preserves_raw(self):
        cases = {
            "doc_date": (" 29 февраля 2024 г. ", "2024-02-29"),
            "vehicle_model": (" Ё   Марка	Модель ", "Ё Марка Модель"),
            "vehicle_plate": (" a123-Вc 77 ", "А123ВС77"),
            "odometer_start": ("1 234 км", 1234),
            "odometer_end": ("1'245.0 km", 1245),
            "distance_km": ("1 234,50 км", "1234.50"),
            "departure_time": ("8:00", "08:00"),
            "return_time": ("17.30", "17:30"),
            "working_hours": ("8 ч 30 мин", 510),
            "driver_name": (" Фамилия-Двойная   И. П. ", "Фамилия-Двойная И. П."),
        }
        self.assertEqual(list(cases), CLASSES)
        for name, (raw, expected) in cases.items():
            with self.subTest(name=name):
                result = self.engine.normalize(recognition(name, raw))
                self.assertEqual((result.normalized_value, result.normalization_status), (expected, "normalized"))
                self.assertEqual(result.raw_text, raw)
                self.assertFalse(hasattr(result, "confirmed_value"))

    def test_formats_and_ambiguous_values(self):
        for raw in ("29.02.2024", "29/02/2024", "29-02-2024", "2024-02-29"):
            self.assertEqual(self.engine.normalize(recognition("doc_date", raw)).normalized_value, "2024-02-29")
        for name, raw, expected in (
            ("doc_date", "29.02.2023", "unparseable"), ("doc_date", "7/8/24", "ambiguous"),
            ("doc_date", "7 августа", "ambiguous"), ("odometer_start", "1,5", "unparseable"),
            ("distance_km", "1.234", "ambiguous"), ("distance_km", "−1", "unparseable"),
            ("distance_km", "2О0", "unparseable"), ("departure_time", "8:80", "unparseable"),
            ("return_time", "8", "ambiguous"), ("working_hours", "8,5", "ambiguous"),
            ("vehicle_plate", "АА123477", "unsupported"), ("vehicle_plate", "А000ВС00", "unparseable"),
        ):
            with self.subTest(name=name, text=raw):
                result = self.engine.normalize(recognition(name, raw))
                self.assertEqual(result.normalization_status, expected)
                self.assertIsNone(result.normalized_value)
        self.assertEqual(self.engine.normalize(recognition("working_hours", "1,01 ч")).normalized_value, "60.60")
        self.assertEqual(self.engine.normalize(recognition("working_hours", "27:30")).normalized_value, 1650)
        tentative = self.engine.normalize(recognition("vehicle_plate", "А1О3ВС77"))
        self.assertIsNone(tentative.normalized_value)
        self.assertEqual(tentative.suggested_value, "А103ВС77")

    def test_blank_punctuation_and_unavailable(self):
        for text, status, expected in (("", "no_text_returned", "no_text_returned"),
                                        (" — . ", "suspicious_text", "suspicious_text"),
                                        (None, "failed", "not_processed")):
            row = self.engine.normalize(recognition("driver_name", text, status=status))
            self.assertEqual((row.raw_text, row.normalization_status, row.normalized_value), (text, expected, None))


class ValidationTests(unittest.TestCase):
    def rule(self, code, front=(), back=(), context=None, changes=None, reference=None, **fixture_args):
        config = load_config()
        if changes:
            for key, patch in changes.items():
                config["rules"][key].update(patch)
        report = build_validated(fixture(front, back, **fixture_args), config, reference,
                                 {WAYBILL: context} if context else None)
        return next(r for r in report["waybills"][0]["validation_results"] if r["rule_code"] == code)

    def test_v001_negative_difference(self):
        r = self.rule("V001", [("odometer_start", "10"), ("odometer_end", "9")])
        self.assertEqual((r["status"], r["evidence"]["difference"]), ("failed", -1))

    def test_v002_exact_distance_tolerance_and_negative_prerequisite(self):
        readings = [("odometer_start", "10"), ("odometer_end", "12")]
        self.assertEqual(self.rule("V002", readings, [("distance_km", "2,05")])["status"], "failed")
        self.assertEqual(self.rule("V002", readings, [("distance_km", "2,05")],
                                   changes={"V002": {"tolerance": "0.05"}})["status"], "passed")
        self.assertEqual(self.rule("V002", readings[::-1] + [("odometer_end", "8")],
                                   [("distance_km", "2")])["status"], "not_evaluated")
        self.assertEqual(self.rule("V002", [("odometer_start", "12"), ("odometer_end", "10")],
                                   [("distance_km", "2")])["explanation"], "negative_odometer_difference")

    def test_v003_equal_times_and_midnight(self):
        times = [("departure_time", "23:00"), ("return_time", "1:00")]
        self.assertEqual(self.rule("V003", times)["explanation"], "possible_midnight_crossing")
        self.assertEqual(self.rule("V003", times, context={"confirmed_return_day_offset": 1})
                         ["evidence"]["elapsed_minutes"], 120)
        self.assertEqual(self.rule("V003", [("departure_time", "8:00"), ("return_time", "8:00")])
                         ["explanation"], "equal_times_ambiguous")

    def test_v004_business_basis_breaks_and_warning(self):
        times = [("departure_time", "8:00"), ("return_time", "17:00")]
        required = [("working_hours", "8 ч")]
        self.assertEqual(self.rule("V004", times, required)["status"], "warning")
        change = {"V004": {"duration_basis": "elapsed_minus_breaks"}}
        self.assertEqual(self.rule("V004", times, required, changes=change)["status"], "not_evaluated")
        self.assertEqual(self.rule("V004", times, required, context={"confirmed_break_minutes": 60},
                                   changes=change)["status"], "passed")
        self.assertEqual(self.rule("V004", times, required, context={"confirmed_break_minutes": 30},
                                   changes=change)["status"], "warning")

    def test_v005_plate_format_categories(self):
        for text, status in (("a123ВС77", "passed"), ("А000ВС00", "failed"),
                             ("AA123477", "warning"), ("А1О3ВС77", "warning")):
            self.assertEqual(self.rule("V005", [("vehicle_plate", text)])["status"], status)

    def test_v006_requires_explicit_reference_date(self):
        self.assertEqual(self.rule("V006", [("doc_date", "29.02.2023")])["status"], "failed")
        self.assertEqual(self.rule("V006", [("doc_date", "29.02")])["status"], "warning")
        changes = {"V006": {"thresholds": {"min_date": None, "max_date": None, "max_future_days": 0}}}
        value = [("doc_date", "2024-02-29")]
        self.assertEqual(self.rule("V006", value, changes=changes)["status"], "not_evaluated")
        self.assertEqual(self.rule("V006", value, changes=changes, reference=date(2024, 2, 28))["status"], "failed")

    def test_v007_distinguishes_detection_content_and_operator_context(self):
        event = {"correction_id": "empty", "waybill_id": WAYBILL, "class_id": 9, "class_name": "driver_name",
                 "previous_value": None, "corrected_value": None, "selected_candidate_id": None,
                 "correction_reason": "verified blank", "operator_id": "fixture",
                 "created_at": "2024-01-01T00:00:00Z", "action": "confirm_empty"}
        r = self.rule("V007", [("doc_date", "", "primary", "no_text_returned"),
                               ("odometer_start", "—", "primary", "suspicious_text"),
                               ("vehicle_model", "один"), ("vehicle_model", "два")],
                      context={"corrections": [event]})
        rows = {row["field"]: row["state"] for row in r["evidence"]["fields"]}
        self.assertEqual(rows["doc_date"], "missing_recognition")
        self.assertEqual(rows["odometer_start"], "ambiguous_value")
        self.assertEqual(rows["vehicle_model"], "conflicting_candidates")
        self.assertEqual(rows["driver_name"], "confirmed_empty")
        self.assertEqual(rows["vehicle_plate"], "missing_detection")

    def test_v008_no_fabricated_confidence(self):
        threshold = {"V008": {"thresholds": {"min_recognition_confidence": "0.8"}}}
        self.assertEqual(self.rule("V008", [("vehicle_model", "Марка")], changes=threshold)["status"], "not_evaluated")
        r = self.rule("V008", [("vehicle_model", "Марка", "candidate")], changes=threshold)
        self.assertEqual(r["evidence"]["observations"]["front-0"], ["candidate_confidence_group"])

    def test_v009_requires_verified_vehicle_and_continuity(self):
        fields = [("doc_date", "02.03.2024"), ("odometer_start", "11")]
        ctx = {"confirmed_vehicle_id": "fleet-1", "confirmed_vehicle_plate": "А123ВС77",
               "contiguous_previous_waybill_id": "previous",
               "intermediate_trips_excluded": True, "odometer_replaced": False,
               "previous_documents": [{"waybill_id": "previous", "confirmed_vehicle_id": "fleet-1",
                                       "doc_date": "2024-03-01", "confirmed_odometer_end": 10,
                                       "confirmed_vehicle_plate": "А123ВС77"}]}
        self.assertEqual(self.rule("V009", fields)["status"], "not_evaluated")
        self.assertEqual(self.rule("V009", fields, context=ctx)["status"], "warning")
        self.assertEqual(self.rule("V009", fields, context={**ctx, "odometer_replaced": True})["status"], "not_evaluated")

    def test_v010_different_import_same_sha_vs_logical_duplicate(self):
        previous = {"waybill_id": "previous", "source_document_id": SOURCE, "source_ingest_id": "old"}
        self.assertEqual(self.rule("V010", context={"source_ingest_id": "current", "previous_documents": [previous]})
                         ["explanation"], "exact_pdf_sha256_duplicate")
        self.assertEqual(self.rule("V010", context={"source_ingest_id": "old", "previous_documents": [previous]})
                         ["status"], "not_evaluated")
        values = {"doc_date": "2024-02-29", "vehicle_plate": "А123ВС77", "odometer_start": 20, "odometer_end": 30,
                  "departure_time": "08:00", "return_time": "18:00"}
        fields = [(key, str(value)) for key, value in values.items()]
        context = {"confirmed_vehicle_id": "fleet-1",
                   "corrections": [event(key, "confirm_unchanged", value, value) for key, value in values.items()],
                   "previous_documents": [{"confirmed_values": values, "waybill_id": "previous",
                                           "confirmed_vehicle_id": "fleet-1"}]}
        self.assertEqual(self.rule("V010", fields, context=context)["explanation"], "potential_logical_duplicate")

    def test_v011_original_grouping_warnings(self):
        warnings = [{"code": "V011", "reason": "missing_back"}]
        r = self.rule("V011", grouping="incomplete", warnings=warnings)
        self.assertEqual((r["status"], r["evidence"]["warnings"]), ("warning", warnings))
        self.assertFalse(self.rule("V011")["evidence"]["independently_confirmed"])

    def test_v012_thresholds_needing_history_or_duration(self):
        fields = [("distance_km", "75.5")]
        changes = {"V012": {"enabled": True, "thresholds": {"max_distance_km": "90", "max_average_speed_kmh": "140",
                                          "historical_median_multiplier": "2"}}}
        self.assertEqual(self.rule("V012", back=fields)["status"], "not_evaluated")
        self.assertEqual(self.rule("V012", back=fields, changes=changes)["status"], "not_evaluated")
        r = self.rule("V012", back=fields, changes=changes, context={
            "confirmed_elapsed_minutes": 30, "confirmed_vehicle_id": "fleet-1", "confirmed_vehicle_distances_km": [30, 50]})
        self.assertEqual(r["status"], "warning")
        self.assertTrue(r["evidence"]["exceeded"]["max_average_speed_kmh"])

    def test_resolution_reproducibility_and_json(self):
        report = fixture([("odometer_start", "10"), ("odometer_start", "11", "candidate"),
                          ("doc_date", "29.02.2024")], [("doc_date", "2024-02-29")])
        original = deepcopy(report)
        def replay():
            result = build_validated(report, load_config())
            result.pop("processing_time_ms")
            result["waybills"][0].pop("processing_time_ms")
            return result
        first = replay()
        self.assertEqual(encode(first), encode(replay()))
        self.assertEqual(report, original)
        row = first["waybills"][0]
        self.assertEqual(row["fields"]["odometer_start"]["state"], "conflicting_values")
        self.assertEqual(row["fields"]["doc_date"]["state"], "multiple_candidates")
        self.assertEqual(row["fields"]["distance_km"]["state"], "missing")
        self.assertEqual(len(row["field_candidates"]["odometer_start"]), 2)
        self.assertNotIn("confirmed_value", encode(row))
        self.assertEqual(next(r for r in row["validation_results"] if r["rule_code"] == "V006")["status"], "passed")
        report["pages"][0]["recognitions"].pop()
        with self.assertRaisesRegex(ValueError, "inventory"):
            replay()


def event(name, action, previous, corrected, candidate=None, suffix=""):
    return {"correction_id": name+suffix, "waybill_id": WAYBILL, "class_id": CLASSES.index(name),
            "class_name": name, "previous_value": previous, "corrected_value": corrected,
            "selected_candidate_id": candidate, "correction_reason": "fixture review",
            "operator_id": "fixture-operator", "created_at": "2024-03-01T09:00:00Z", "action": action}


class FinalizationTests(unittest.TestCase):
    values = {"doc_date": "2024-02-29", "vehicle_model": "Марка", "vehicle_plate": "А123ВС77",
              "odometer_start": 96000, "odometer_end": 96100, "distance_km": "100",
              "departure_time": "08:00", "return_time": "22:00", "working_hours": 840, "driver_name": "Фамилия И. И."}

    def report(self, **overrides):
        values = {**self.values, **overrides}
        front = [(key, str(value)) for key, value in values.items()
                 if key not in {"working_hours", "distance_km"} and value is not None]
        back = [(key, str(values[key]) + (" мин" if key == "working_hours" else ""))
                for key in ("working_hours", "distance_km") if values[key] is not None]
        return fixture(front, back)

    def results(self, report, contexts=None, previous=None):
        output = build_validated(report, load_config(), contexts={WAYBILL: contexts} if contexts else None,
                                 previous=previous)
        item = output["waybills"][0]
        return output, item, {r["rule_code"]: r for r in item["validation_results"]}

    def confirmations(self, **overrides):
        return [event(key, "confirm_unchanged", value, value) for key, value in {**self.values, **overrides}.items()
                if value is not None]

    def test_exact_defaults_complete_and_time(self):
        config = load_config()["rules"]
        self.assertEqual(config["V003"]["mode"], "manual")
        self.assertEqual((config["V002"]["tolerance"], config["V004"]["tolerance"]), ("0", "0"))
        self.assertFalse(config["V012"]["enabled"])
        self.assertEqual(config["V007"]["required_fields"], CLASSES)
        _, item, rules = self.results(self.report(), {"corrections": self.confirmations()})
        self.assertTrue(item["confirmation_readiness"]["can_confirm"])
        for code in ("V001", "V002", "V003", "V004", "V005", "V006", "V007"):
            self.assertEqual(rules[code]["status"], "passed")
        self.assertEqual(rules["V012"]["explanation"], "rule_disabled")
        _, _, rules = self.results(self.report(distance_km="99", working_hours=839))
        self.assertEqual((rules["V002"]["status"], rules["V004"]["status"]), ("failed", "warning"))
        _, _, rules = self.results(self.report(odometer_end=95999, distance_km=None))
        self.assertEqual((rules["V001"]["status"], rules["V002"]["explanation"]),
                         ("failed", "negative_odometer_difference"))

    def test_midnight_and_elapsed_minutes(self):
        overrides = {"departure_time": "22:00", "return_time": "06:00", "working_hours": 480}
        report = self.report(**overrides)
        ctx = {"corrections": self.confirmations(**overrides)}
        _, item, rules = self.results(report, ctx)
        self.assertFalse(item["confirmation_readiness"]["can_confirm"])
        self.assertEqual((rules["V003"]["status"], rules["V004"]["status"]), ("warning", "not_evaluated"))
        _, item, rules = self.results(report, {**ctx, "confirmed_return_day_offset": 1})
        self.assertTrue(item["confirmation_readiness"]["can_confirm"])
        self.assertEqual(rules["V004"]["evidence"]["calculated_minutes"], 480)

    def test_each_missing_field_preserves_draft_and_blocks_approval(self):
        for key in self.values:
            with self.subTest(field=key):
                change = {key: None}
                _, item, _ = self.results(self.report(**change), {"corrections": self.confirmations(**change)})
                ready = item["confirmation_readiness"]
                self.assertTrue(ready["can_save_draft"])
                self.assertFalse(ready["can_confirm"])
                self.assertEqual(ready["missing_required_fields"], [key])
        overrides = {"odometer_end": 96000, "distance_km": "0"}
        _, item, rules = self.results(self.report(**overrides), {"corrections": self.confirmations(**overrides)})
        self.assertTrue(item["confirmation_readiness"]["can_confirm"])
        self.assertEqual(rules["V002"]["status"], "passed")

    def test_replay_preserves_input_history_and_operator_additions(self):
        report = self.report(distance_km="99", driver_name=None)
        untouched = deepcopy(report)
        original, _, _ = self.results(report)
        ctx = {"corrections": self.confirmations(distance_km=None, driver_name=None) + [
            event("distance_km", "correct_value", "99", "100"),
            event("driver_name", "add_value", None, self.values["driver_name"])]}
        revised, item, rules = self.results(report, ctx, original)
        self.assertTrue(item["confirmation_readiness"]["can_confirm"])
        self.assertEqual(rules["V002"]["status"], "passed")
        self.assertEqual(item["initial_validation_results"][1]["status"], "failed")
        self.assertEqual(item["field_candidates"]["driver_name"], [])
        self.assertEqual(item["field_candidates"]["distance_km"][0]["normalization"]["raw_text"], "99")
        self.assertEqual(revised["validation_run"]["previous_run_id"], original["validation_run"]["run_id"])
        self.assertEqual(revised["validation_run"], self.results(report, ctx, original)[0]["validation_run"])
        self.assertEqual(report, untouched)
        with self.assertRaisesRegex(ValueError, "correction history"):
            self.results(report, previous=revised)
        ctx["corrections"].append(event("driver_name", "confirm_empty", self.values["driver_name"], None,
                                        suffix="-empty"))
        _, item, _ = self.results(report, ctx, revised)
        self.assertEqual(item["confirmation_readiness"]["missing_required_fields"], ["driver_name"])

    def test_warnings_do_not_block_confirmed_waybill(self):
        report = self.report(working_hours=839)
        ctx = {"corrections": self.confirmations(working_hours=839), "confirmed_vehicle_id": "fixture-car",
               "contiguous_previous_waybill_id": "prior", "odometer_replaced": False,
               "intermediate_trips_excluded": True, "previous_documents": [
                   {"waybill_id": "prior", "confirmed_vehicle_id": "fixture-car",
                    "confirmed_vehicle_plate": self.values["vehicle_plate"], "doc_date": "2024-02-28",
                    "confirmed_odometer_end": 95999}],
               "warning_acknowledgements": [{"rule_code": "V004", "operator_id": "fixture-operator",
                                             "created_at": "2024-03-01T09:01:00Z"}]}
        _, item, rules = self.results(report, ctx)
        self.assertTrue(item["confirmation_readiness"]["can_confirm"])
        self.assertEqual((rules["V004"]["status"], rules["V009"]["status"]), ("warning", "warning"))
        self.assertIn({"rule_code": "V004", "acknowledged": True}, item["confirmation_readiness"]["warnings"])

    def test_conflict_resolver_primary_and_candidate_provenance(self):
        cases = [
            ([("doc_date", "2024-02-29")], [], "single_candidate", None),
            ([("doc_date", "2023-02-29")], [], "unresolved", "unparseable_value"),
            ([("doc_date", "2024-02-29", "candidate")], [], "single_candidate", "candidate_only"),
            ([("doc_date", "2024-02-29")]*2, [], "multiple_candidates", "unmet_precondition"),
            ([("doc_date", "2024-02-29"), ("doc_date", "2024-02-28")], [], "conflicting_values", "conflicting_candidates"),
            ([("doc_date", "2024-02-29"), ("doc_date", "2024-02-28", "candidate")], [], "conflicting_values", "conflicting_candidates"),
            ([], [], "missing", "missing_detection"),
            ([("doc_date", "2024-02-29")], [("doc_date", "2024-02-29")], "multiple_candidates", None),
            ([("doc_date", "2024-02-29")], [("doc_date", "2024-02-28")], "conflicting_values", "conflicting_candidates"),
        ]
        for front, back, expected, reason in cases:
            with self.subTest(front=front, back=back):
                _, item, rules = self.results(fixture(front, back))
                self.assertEqual(item["fields"]["doc_date"]["state"], expected)
                self.assertEqual(item["field_review"]["doc_date"]["effective_value"], None if reason else "2024-02-29")
                if reason and expected != "unresolved":
                    self.assertEqual(rules["V006"]["evidence"]["unavailable_inputs"]["doc_date"], reason)
        report = fixture([("doc_date", "2024-02-29"), ("doc_date", "2024-02-28", "candidate")])
        ctx = {"corrections": [event("doc_date", "select_candidate", None, "2024-02-29", "front-0")]}
        _, item, rules = self.results(report, ctx)
        self.assertEqual(item["confirmation_readiness"]["unresolved_conflicts"], [])
        self.assertEqual(rules["V008"]["evidence"]["historical_conflicts"], ["doc_date"])
        self.assertEqual(len(item["field_candidates"]["doc_date"]), 2)

    def test_equal_models_on_two_sides_keep_provenance_and_grouping_warning(self):
        tagged = fixture([("vehicle_model", "Марка")], [("vehicle_model", "Марка")],
                         grouping="ambiguous", warnings=[{"code": "V011", "reason": "repeated_back"}])
        _, item, rules = self.results(tagged)
        self.assertEqual(item["fields"]["vehicle_model"]["state"], "multiple_candidates")
        self.assertEqual(item["field_review"]["vehicle_model"]["effective_value"], "Марка")
        self.assertEqual({c["page_type"] for c in item["field_candidates"]["vehicle_model"]}, {"front", "back"})
        self.assertEqual(rules["V011"]["evidence"]["warnings"], tagged["groups"][0]["warnings"])
