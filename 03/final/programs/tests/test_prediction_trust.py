import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prediction_trust import (
    CONFIG,
    FIXTURE_KEYS,
    calculate_trust_signals,
    load_predictions,
    sorted_strategy,
)


class PredictionTrustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "results/prediction_trust"
        cls.passport = pd.read_csv(cls.output / "passport.csv", parse_dates=["date"])
        cls.tiers = pd.read_csv(cls.output / "tier_metrics.csv")
        cls.curve = pd.read_csv(cls.output / "coverage_risk.csv")
        cls.casebook = pd.read_csv(cls.output / "casebook.csv", parse_dates=["date"])
        cls.manifest = json.loads((cls.output / "run.json").read_text(encoding="utf-8"))

    def test_passport_has_one_row_per_frozen_fixture(self):
        self.assertEqual(len(self.passport), 3198)
        self.assertFalse(self.passport.duplicated(FIXTURE_KEYS).any())
        self.assertEqual(set(self.passport["trust_tier"]), {"green", "yellow", "red"})
        self.assertTrue(np.isfinite(self.passport["ensemble_jsd"]).all())
        self.assertTrue(self.passport["trust_rank"].is_unique)
        self.assertEqual(set(self.passport["trust_rank"]), set(range(1, 3199)))

    def test_tiers_follow_preregistered_rules(self):
        red = (
            (self.passport["full_margin"] < CONFIG["red_margin"])
            | (self.passport["full_agreement_votes"] <= CONFIG["red_max_full_votes"])
        )
        green = (
            ~red
            & (self.passport["full_agreement_votes"] == 4)
            & (self.passport["full_margin"] >= CONFIG["green_margin"])
        )
        expected = np.select([red, green], ["red", "green"], default="yellow")
        np.testing.assert_array_equal(self.passport["trust_tier"], expected)

    def test_outcome_changes_cannot_change_trust_signals(self):
        predictions = load_predictions()
        before = calculate_trust_signals(predictions)
        changed = predictions.copy()
        changed["target"] = changed["target"].map({"A": "H", "H": "D", "D": "A"})
        after = calculate_trust_signals(changed)
        signal_columns = [
            "full_confidence",
            "full_margin",
            "full_normalized_entropy",
            "full_agreement_votes",
            "max_consensus_votes",
            "ensemble_jsd",
            "chosen_probability_range",
            "trust_tier",
            "trust_reason",
            "trust_rank",
            "risk_percentile",
        ]
        pd.testing.assert_frame_equal(before[signal_columns], after[signal_columns])

    def test_primary_ranking_and_coverage_are_reproducible(self):
        ordered = sorted_strategy(self.passport, "consensus_margin")
        rank_order = self.passport.sort_values("trust_rank").reset_index(drop=True)
        pd.testing.assert_frame_equal(
            ordered[FIXTURE_KEYS], rank_order[FIXTURE_KEYS], check_dtype=False
        )
        row = self.curve[
            (self.curve["strategy"] == "consensus_margin")
            & (self.curve["requested_coverage"] == 0.5)
        ].iloc[0]
        retained = ordered.iloc[: int(np.ceil(0.5 * len(ordered)))]
        self.assertEqual(int(row["n_matches"]), len(retained))
        self.assertAlmostEqual(row["full_accuracy"], retained["full_correct"].mean())
        self.assertAlmostEqual(row["full_log_loss"], retained["full_log_loss"].mean())

    def test_tiers_partition_errors_and_casebook_is_mechanical(self):
        selected = self.tiers[self.tiers["trust_tier"] != "overall"]
        self.assertEqual(int(selected["n_matches"].sum()), 3198)
        self.assertAlmostEqual(selected["captured_error_share"].sum(), 1.0)
        caught = self.casebook[self.casebook["case_type"] == "red_caught_error"]
        false_alarm = self.casebook[self.casebook["case_type"] == "red_false_alarm"]
        green_failure = self.casebook[self.casebook["case_type"] == "green_failure"]
        self.assertTrue((caught["trust_tier"] == "red").all())
        self.assertTrue((caught["full_correct"] == False).all())
        self.assertTrue((false_alarm["full_correct"] == True).all())
        self.assertTrue((green_failure["trust_tier"] == "green").all())
        self.assertTrue((green_failure["full_correct"] == False).all())
        self.assertEqual(self.manifest["case_counts"]["confident_error_flagged"], 0)

    def test_manifest_hashes_cover_all_published_artifacts(self):
        self.assertFalse(self.manifest["models_retrained"])
        self.assertFalse(self.manifest["outcomes_used_for_tiering"])
        self.assertEqual(
            self.manifest["protocol_commit"],
            "e29fd4ee326a2d7cac5bb0509ff82c1a1b85a0e3",
        )
        for name, expected in self.manifest["provenance"]["outputs"].items():
            actual = hashlib.sha256((self.output / name).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, name)


if __name__ == "__main__":
    unittest.main()
