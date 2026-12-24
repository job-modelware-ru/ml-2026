from unittest import TestCase

import numpy as np

from app.ml.page_classifier import (HogFeatures, OcrRules, PageClassifier, PagePrediction,
                                    PageReference, fit_svm, score_ocr_headings, svm_predictions)
from app.ml.waybill_grouper import WaybillGrouper


class PageClassificationTests(TestCase):
    def test_fixed_heading_rules_and_unknown(self):
        self.assertEqual(score_ocr_headings(["Путевой лист", "показания спидометра"])[0], "front")
        self.assertEqual(score_ocr_headings(["Общий пробег", "часы работы"])[0], "back")
        self.assertEqual(score_ocr_headings(["Произвольный текст 123"])[0], "unknown")
        self.assertEqual(score_ocr_headings(["Общий пробег", "показания спидометра"])[2],
                         ("conflicting_headings",))

    def test_classifier_formats_score_and_abstains_at_threshold(self):
        class Reader:
            def readtext(self, _pixels, **_kwargs):
                return ["Путевой лист"]

        reference = PageReference("source", "page", 9)
        input_matrix = np.tile(np.arange(16, dtype=np.uint8) * 16, (16, 1))
        accepted = PageClassifier(OcrRules(Reader()), 3).classify(reference, input_matrix)
        rejected = PageClassifier(OcrRules(Reader()), 4).classify(reference, input_matrix)
        self.assertEqual((accepted.page_id, accepted.page_index, accepted.page_type, accepted.decision_score),
                         ("page", 9, "front", 3.0))
        self.assertGreaterEqual(accepted.processing_time_ms, 0)
        self.assertEqual((rejected.page_type, rejected.warnings), ("unknown", ("low_decision_score",)))

    def test_invalid_or_empty_input_is_unknown(self):
        ref = PageReference("document", "page", 1)
        classifier = PageClassifier(OcrRules(None), 1)
        for invalid in (None, np.zeros((0, 0), np.uint8), np.zeros((16, 16, 4), np.uint8),
                        np.ones((16, 16), np.float32)):
            self.assertEqual(classifier.classify(ref, invalid).warnings, ("invalid_image",))
        blank = classifier.classify(ref, np.full((16, 16), 255, np.uint8))
        self.assertEqual((blank.page_type, blank.decision_score, blank.warnings),
                         ("unknown", None, ("insufficient_visible_content",)))
        with self.assertRaises(ValueError):
            PageReference("document", "p", 0)

    def test_hog_and_svm_are_reproducible(self):
        matrix = np.arange(600, dtype=np.uint8).reshape((20, 30))
        for mode in ("gray", "clahe", "otsu"):
            extractor = HogFeatures(mode)
            self.assertTrue(np.array_equal(extractor.extract(matrix), extractor.extract(matrix)))
        pooled = HogFeatures("gray", pool_blocks=True)
        self.assertEqual(pooled.extract(matrix).shape, (5 * 4 * 36,))
        features = [[-3, 0], [-2, 0], [2, 0], [3, 0]]
        labels = ["back", "back", "front", "front"]
        first = svm_predictions(fit_svm(features, labels, 1), features)
        second = svm_predictions(fit_svm(features, labels, 1), features)
        self.assertEqual(first, second)
        self.assertEqual([label for label, _ in first], labels)
        self.assertTrue(all(score > 0 for _, score in first))


class GroupingTests(TestCase):
    def setUp(self):
        self.grouper = WaybillGrouper()

    def predictions(self, roles):
        return [PagePrediction("source", f"p{i}", i, side, "mock", "1")
                for i, side in enumerate(roles, 1)]

    def evaluate(self, roles):
        pages = self.predictions(roles)
        groups = self.grouper.group("source", pages)
        self.assertEqual([page for group in groups for page in group.page_ids], [p.page_id for p in pages])
        self.assertEqual(groups, self.grouper.group("source", pages))
        return groups

    def test_empty_and_single_side(self):
        self.assertEqual(self.evaluate([]), [])
        for role, missing in (("front", "missing_back"), ("back", "missing_front")):
            [group] = self.evaluate([role])
            self.assertEqual(group.grouping_status, "incomplete")
            self.assertEqual((group.warnings[0].code, group.warnings[0].reason), ("V011", missing))

    def test_complete_pairs(self):
        [pair] = self.evaluate(["front", "back"])
        self.assertEqual((pair.front_page_id, pair.back_page_id, pair.grouping_status), ("p1", "p2", "complete"))
        groups = self.evaluate(["front", "back", "front", "back"])
        self.assertEqual([g.grouping_status for g in groups], ["complete", "complete"])
        self.assertNotEqual(groups[0].waybill_id, groups[1].waybill_id)

    def test_repeat_and_reversed_order(self):
        for order, reason in ((["front", "front", "back"], "repeated_front"),
                              (["front", "back", "back"], "repeated_back"),
                              (["back", "front"], "back_before_front")):
            groups = self.evaluate(order)
            self.assertTrue(all(g.grouping_status == "ambiguous" for g in groups))
            self.assertTrue(all(reason in {w.reason for w in g.warnings} for g in groups))

    def test_unknown_interrupts_a_pair(self):
        groups = self.evaluate(["front", "unknown", "back"])
        self.assertEqual([g.grouping_status for g in groups], ["ambiguous", "unknown", "ambiguous"])
        self.assertTrue(all(len(g.page_ids) == 1 for g in groups))

    def test_gaps_and_document_boundary(self):
        first, _, third = self.predictions(["front", "unknown", "back"])
        groups = self.grouper.group("source", [first, third])
        self.assertEqual([g.grouping_status for g in groups], ["incomplete", "incomplete"])
        other = PagePrediction("other", "p2", 2, "back", "mock", "1")
        for bad in ([first, other], [third, first], [first, first]):
            with self.assertRaises(ValueError):
                self.grouper.group("source", bad)
