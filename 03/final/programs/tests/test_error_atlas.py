import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from error_atlas import CONFIG, KEYS, MODELS, build_match_diagnostics, load_frozen_predictions
from experiment import CLASSES


class ErrorAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "results/error_atlas"
        cls.stored = pd.read_csv(cls.output / "match_diagnostics.csv", parse_dates=["date"])
        cls.strata = pd.read_csv(cls.output / "strata_metrics.csv")
        cls.casebook = pd.read_csv(cls.output / "casebook.csv", parse_dates=["date"])
        cls.manifest = json.loads((cls.output / "run.json").read_text(encoding="utf-8"))

    def test_one_diagnostic_row_per_frozen_fixture(self):
        self.assertEqual(len(self.stored), 3198)
        self.assertFalse(self.stored.duplicated(KEYS).any())
        self.assertEqual(set(self.stored["league"]), {"epl", "bundesliga", "laliga"})
        self.assertEqual(
            set(self.stored["season"]), {"2022-2023", "2023-2024", "2024-2025"}
        )

    def test_saved_probabilities_and_losses_are_consistent(self):
        target_index = self.stored["target"].map({label: i for i, label in enumerate(CLASSES)}).to_numpy()
        for model in MODELS:
            probability = self.stored[[f"{model}_p_{label}" for label in CLASSES]].to_numpy()
            np.testing.assert_allclose(probability.sum(axis=1), 1.0)
            true_probability = probability[np.arange(len(self.stored)), target_index]
            np.testing.assert_allclose(
                self.stored[f"{model}_log_loss"], -np.log(true_probability)
            )
            self.assertTrue((self.stored[f"{model}_confidence"] >= 1 / 3).all())

    def test_rebuild_matches_saved_diagnostics(self):
        rebuilt = build_match_diagnostics(load_frozen_predictions())
        columns = [
            *KEYS,
            "baseline_log_loss",
            "full_log_loss",
            "delta_log_loss",
            "decision_agreement",
            "error_flow",
        ]
        pd.testing.assert_frame_equal(
            rebuilt[columns].reset_index(drop=True),
            self.stored[columns].reset_index(drop=True),
            check_dtype=False,
        )

    def test_every_preregistered_axis_partitions_all_matches(self):
        expected_axes = {
            "league",
            "season",
            "actual_outcome",
            "baseline_confidence",
            "elo_balance",
            "xg_depth",
            "promoted_team",
            "congestion",
            "season_phase",
            "decision_agreement",
        }
        self.assertEqual(set(self.strata["axis"]) - {"overall"}, expected_axes)
        for axis in expected_axes:
            self.assertEqual(int(self.strata.loc[self.strata["axis"] == axis, "n_matches"].sum()), 3198)
        overall = self.strata[self.strata["axis"] == "overall"].iloc[0]
        self.assertAlmostEqual(
            overall["delta_log_loss"], self.stored["delta_log_loss"].mean()
        )

    def test_casebook_rules_are_mechanical(self):
        confident = self.casebook[self.casebook["case_type"] == "confident_error"]
        for model in MODELS:
            selected = confident[confident["model"] == model]
            self.assertTrue((selected[f"{model}_confidence"] >= CONFIG["confidence_threshold"]).all())
            self.assertTrue((selected[f"{model}_decision"] != selected["target"]).all())
        improvements = self.casebook[
            self.casebook["case_type"] == "strong_probability_improvement"
        ]
        harms = self.casebook[self.casebook["case_type"] == "strong_probability_harm"]
        self.assertTrue((improvements["delta_log_loss"] <= -CONFIG["strong_delta_threshold"]).all())
        self.assertTrue((harms["delta_log_loss"] >= CONFIG["strong_delta_threshold"]).all())
        self.assertTrue((self.casebook[self.casebook["selected_for_report"]]["rank"] <= 10).all())

    def test_manifest_hashes_cover_all_published_artifacts(self):
        self.assertFalse(self.manifest["models_retrained"])
        self.assertEqual(self.manifest["protocol_commit"], "ef0ddb1d50da9390d24b9b5bc6feb11e66504ed1")
        self.assertEqual(self.manifest["n_matches"], 3198)
        for name, expected in self.manifest["provenance"]["outputs"].items():
            actual = hashlib.sha256((self.output / name).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, name)


if __name__ == "__main__":
    unittest.main()
