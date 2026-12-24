from unittest import TestCase

from training.scripts.final_evaluation import group_inventory
from training.scripts.final_metrics import detection_scores, page_scores


class FinalMetricsTests(TestCase):
    def test_group_warning_objects_and_order(self):
        groups = [{"page_ids": ["one"], "grouping_status": "ambiguous",
                   "warnings": [{"code": "V011", "reason": "missing_back"}]},
                  {"page_ids": ["two"], "grouping_status": "unknown", "warnings": []}]
        group = group_inventory(groups, ["one", "two"])
        self.assertEqual(group["warnings"], [("V011", "missing_back")])
        self.assertTrue(group["same_order"])
        self.assertEqual(group["duplicated_pages"], 0)

    def test_score_excludes_absent_class_from_map(self):
        reference = [{"bbox_xyxy": [1, 1, 9, 9], "class_id": 0}]
        rows = [{"bbox_xyxy": [1, 1, 9, 9], "class_id": 0, "confidence": .8},
                {"bbox_xyxy": [1, 1, 9, 9], "class_id": 0, "confidence": .1}]
        primary = detection_scores([(reference, rows)], .15)
        all_rows = detection_scores([(reference, rows)], .01)
        self.assertEqual((primary["tp"], primary["fp"], primary["fn"]), (1, 0, 0))
        self.assertEqual((all_rows["tp"], all_rows["fp"], all_rows["fn"]), (1, 1, 0))
        self.assertAlmostEqual(primary["map50"], .995)
        self.assertIsNone(primary["by_class"]["driver_name"]["ap50"])

    def test_unknown_prediction_is_a_missed_known_side(self):
        result = page_scores([("front", "front"), ("back", "unknown")], [3, 5])
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["macro_f1"], .5)
        self.assertEqual(result["matrix"][1], [0, 0, 1])
        self.assertIsNone(result["by_class"]["unknown"]["recall"])
