from unittest import TestCase
from uuid import uuid4

from app.api.summary_engine import CLASSES, flag_duplicates, metric, overview, project, vehicles


def saved_bill(values, grouping="complete", states=None, context=None, confirmed=(), checks=()):
    info = {"field_review": {name: {"effective_value": values.get(name), "confirmation_status":
                                  "confirmed" if name in confirmed else "unconfirmed"} for name in CLASSES},
            "fields": {name: {"state": (states or {}).get(name, "single_candidate" if name in values else "missing")}
                       for name in CLASSES}, "validation_results": list(checks)}
    return project({"id": uuid4(), "source_id": uuid4(), "run_id": uuid4(), "grouping_status": grouping,
                    "review_status": "draft", "snapshot": info, "context": context or {}})


class DocumentSummaryTests(TestCase):
    def bill(self, **values):
        return saved_bill({"vehicle_plate": "А123ВС77", **values})

    def test_exact_sums_averages_and_zero(self):
        bills = [self.bill(distance_km="0.1234567890123456", working_hours="60.1", odometer_start=3, odometer_end=3),
                 self.bill(distance_km="0.0000000000000004", working_hours="60.2", odometer_start=8, odometer_end=8)]
        car, = vehicles(bills)
        self.assertEqual(car.metrics["reported_distance_km"].value, "0.1234567890123460")
        self.assertEqual(car.metrics["calculated_distance_km"].value, "0")
        self.assertEqual(car.metrics["reported_working_minutes"].value, "120.3")
        self.assertEqual(car.metrics["average_working_minutes"].value, "60.150000")
        self.assertTrue(car.metrics["calculated_distance_km"].preliminary)

    def test_partial_total_preserves_undefined_denominator(self):
        a = self.bill(distance_km="0")
        b = self.bill()
        amount = metric([a, b], "reported_distance_km")
        self.assertEqual((amount.value, amount.included, amount.total, amount.excluded, amount.status),
                         ("0", 1, 2, 1, "partial"))
        self.assertIsNone(metric([b], "reported_distance_km").value)
        self.assertEqual(metric([b], "reported_distance_km").status, "unresolved")
        self.assertEqual(overview([], 1).status, "unavailable")

    def test_conflict_and_missing_identity_do_not_infer_values(self):
        bill = saved_bill({"vehicle_model":"Марка", "distance_km":"10"},
                          states={"vehicle_plate":"conflicting_values", "driver_name":"multiple_candidates"})
        self.assertEqual(bill.fields["vehicle_plate"].status, "conflict")
        self.assertEqual(bill.fields["driver_name"].status, "ambiguous")
        self.assertIsNone(bill.plate)
        self.assertFalse(vehicles([bill]))
        self.assertIsNone(metric([bill], "reported_distance_km").value)

    def test_incomplete_group_and_logical_duplicates_are_excluded(self):
        key = {"vehicle_plate": "А123ВС77", "doc_date":"2025-01-01", "odometer_start": 100,
               "odometer_end":110, "departure_time":"08:00", "return_time":"09:00", "distance_km":"10"}
        a, b = saved_bill(key), saved_bill(key)
        c = saved_bill(key, grouping="incomplete")
        flag_duplicates([a,b])
        self.assertEqual(overview([a,b], 2).potential_duplicates, 2)
        amount = metric([a,b,c], "reported_distance_km")
        self.assertEqual(amount.exclusion_reasons, {"potential_duplicate":2, "unresolved_grouping":1})
        self.assertIsNone(amount.value)

    def test_two_plates_with_same_model_stay_separate(self):
        a = self.bill(vehicle_model="Марка")
        b = self.bill(vehicle_plate="В456КМ99", vehicle_model="Марка")
        self.assertEqual(len(vehicles([a,b])), 2)

    def test_exact_import_warning_keeps_canonical_source_eligible(self):
        bill = saved_bill({"vehicle_plate":"А123ВС77","distance_km":"7"},
                          checks=({"rule_code":"V010","status":"warning","severity":"warning",
                                   "explanation":"exact_pdf_sha256_duplicate"},))
        amount = metric([bill], "reported_distance_km")
        self.assertEqual((amount.value, amount.included, amount.total), ("7", 1, 1))

    def test_reported_calculated_and_midnight_are_independent(self):
        a = self.bill(distance_km="10", odometer_start=20, odometer_end=18, working_hours=55,
                      departure_time="23:00", return_time="01:00")
        self.assertEqual(a.quantities["reported_distance_km"].value, "10")
        self.assertEqual(a.quantities["reported_working_minutes"].value, "55")
        self.assertEqual(a.quantities["calculated_distance_km"].reason, "negative_odometer_difference")
        self.assertEqual(a.quantities["calculated_duration_minutes"].status, "ambiguous")
        self.assertIsNone(a.quantities["calculated_duration_minutes"].value)
        b = saved_bill({"departure_time":"23:00","return_time":"01:00"}, context={"confirmed_return_day_offset":1})
        self.assertEqual(b.quantities["calculated_duration_minutes"].value, "120")

    def test_historical_confirmation_provenance_without_auto_confirm(self):
        bill = saved_bill({"vehicle_plate":"А123ВС77","distance_km":"7"}, confirmed=("vehicle_plate",),
                          checks=({"rule_code":"V002","status":"failed","severity":"error","explanation":"distance_comparison"},))
        self.assertEqual(bill.review_status, "draft")
        self.assertEqual(bill.fields["vehicle_plate"].status, "confirmed")
        self.assertEqual(bill.fields["distance_km"].status, "normalized")
        self.assertEqual(overview([bill], 1).discrepancies, 1)
