import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from market_anchor import (
    CONFIG,
    MODELS,
    PROTOCOL_COMMIT,
    fit_market_anchors,
    load_inputs,
    log_pool,
)


class MarketAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load_inputs()
        cls.weights, cls.tuning, cls.predictions = fit_market_anchors(cls.frame)
        cls.results = ROOT / "results/market_anchor"
        cls.comparisons = pd.read_csv(cls.results / "comparisons.csv")
        cls.strategies = pd.read_csv(cls.results / "strategy_metrics.csv")

    def test_log_pool_endpoints_are_exact(self):
        market = np.array([[0.2, 0.3, 0.5], [0.6, 0.25, 0.15]])
        model = np.array([[0.4, 0.2, 0.4], [0.3, 0.3, 0.4]])
        np.testing.assert_array_equal(log_pool(market, model, 0.0), market)
        np.testing.assert_array_equal(log_pool(market, model, 1.0), model)
        middle = log_pool(market, model, 0.37)
        self.assertTrue((middle > 0).all())
        np.testing.assert_allclose(middle.sum(axis=1), 1.0)

    def test_forward_prediction_coverage(self):
        self.assertEqual(len(self.predictions), 2132 * len(MODELS))
        self.assertEqual(set(self.predictions["season"]), {"2023-2024", "2024-2025"})
        counts = self.predictions.groupby("candidate").size()
        self.assertTrue((counts == 2132).all())
        self.assertFalse(
            self.predictions.duplicated(
                ["candidate", "league", "season", "date", "home", "away"]
            ).any()
        )

    def test_selected_alpha_is_the_grid_minimum_with_conservative_tie_break(self):
        for keys, group in self.tuning.groupby(["fold", "candidate"]):
            expected = group.sort_values(["log_loss", "alpha"]).iloc[0]["alpha"]
            selected = group[group["selected"]]["alpha"].tolist()
            self.assertEqual(selected, [expected], msg=str(keys))

    def test_evaluation_outcomes_do_not_change_their_own_weights(self):
        changed_2023 = self.frame.copy()
        mask_2023 = changed_2023["season"] == "2023-2024"
        changed_2023.loc[mask_2023, "target"] = np.roll(
            changed_2023.loc[mask_2023, "target"].to_numpy(), 1
        )
        changed_weights, _, _ = fit_market_anchors(changed_2023)
        original_first = self.weights[self.weights["evaluation_season"] == "2023-2024"]
        changed_first = changed_weights[
            changed_weights["evaluation_season"] == "2023-2024"
        ]
        np.testing.assert_array_equal(original_first["alpha"], changed_first["alpha"])

        changed_2024 = self.frame.copy()
        mask_2024 = changed_2024["season"] == "2024-2025"
        changed_2024.loc[mask_2024, "target"] = np.roll(
            changed_2024.loc[mask_2024, "target"].to_numpy(), 1
        )
        changed_weights, _, _ = fit_market_anchors(changed_2024)
        np.testing.assert_array_equal(self.weights["alpha"], changed_weights["alpha"])

    def test_closing_market_does_not_affect_tuning_or_forecasts(self):
        changed = self.frame.copy()
        labels = ["A", "D", "H"]
        closing = changed[[f"closing_market_p_{label}" for label in labels]].to_numpy()
        closing = closing[:, [2, 1, 0]]
        for index, label in enumerate(labels):
            changed[f"closing_market_p_{label}"] = closing[:, index]
        weights, _, predictions = fit_market_anchors(changed)
        np.testing.assert_array_equal(self.weights["alpha"], weights["alpha"])
        np.testing.assert_allclose(
            self.predictions[[f"hybrid_p_{label}" for label in labels]],
            predictions[[f"hybrid_p_{label}" for label in labels]],
        )

    def test_all_past_windows_reject_a_model_correction(self):
        self.assertEqual(set(self.weights["alpha"]), {0.0})
        self.assertTrue((self.weights["market_share"] == 1.0).all())
        for label in ["A", "D", "H"]:
            np.testing.assert_array_equal(
                self.predictions[f"hybrid_p_{label}"],
                self.predictions[f"market_p_{label}"],
            )

    def test_primary_comparison_is_neutral_and_not_successful(self):
        primary = self.comparisons[self.comparisons["primary"]].iloc[0]
        self.assertEqual(int(primary["n_matches"]), 2132)
        self.assertAlmostEqual(float(primary["delta_log_loss"]), 0.0, places=14)
        self.assertAlmostEqual(float(primary["ci95_low"]), 0.0, places=14)
        self.assertAlmostEqual(float(primary["ci95_high"]), 0.0, places=14)
        self.assertFalse(bool(primary["criterion_met"]))

    def test_market_anchored_policy_creates_no_value_bets(self):
        metrics = self.strategies.set_index("strategy")
        self.assertEqual(int(metrics.loc["early_market_value_5pct", "n_bets"]), 0)
        self.assertEqual(
            int(metrics.loc["market_plus_full_value_5pct", "n_bets"]), 0
        )

    def test_manifest_points_to_frozen_protocol(self):
        run = json.loads((self.results / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["protocol_commit"], PROTOCOL_COMMIT)
        self.assertFalse(run["models_retrained"])
        self.assertFalse(run["closing_market_used_for_tuning"])
        self.assertFalse(run["future_outcomes_used_for_fold_weight"])
        self.assertFalse(run["betting_policy_changed"])
        self.assertEqual(run["coverage"]["primary_evaluation_matches"], 2132)


if __name__ == "__main__":
    unittest.main()
