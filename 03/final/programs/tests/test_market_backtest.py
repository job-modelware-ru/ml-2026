import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from import_market_odds import audit_against_project
from market_backtest import (
    CONFIG,
    KEYS,
    PROTOCOL_COMMIT,
    devig,
    load_market_frame,
    select_value_bets,
)


class MarketBacktestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load_market_frame()
        cls.bets = pd.read_csv(ROOT / "results/market_backtest/bets.csv")
        cls.metrics = pd.read_csv(ROOT / "results/market_backtest/strategy_metrics.csv")

    def test_saved_odds_cover_every_frozen_fixture_exactly(self):
        odds = pd.read_csv(ROOT / "data/market_odds.csv")
        audit = audit_against_project(odds)
        self.assertEqual(audit["status"], "exact_match")
        self.assertEqual(audit["matched_rows"], 3198)
        self.assertEqual(audit["unmatched_rows"], 0)
        self.assertEqual(audit["target_mismatches"], 0)
        self.assertEqual(audit["score_mismatches"], 0)
        self.assertEqual(audit["complete_required_odds_rows"], 3198)

    def test_devig_probabilities_sum_to_one_and_report_overround(self):
        odds = np.array([[2.0, 3.0, 4.0], [1.5, 4.5, 7.0]])
        probability, overround = devig(odds)
        np.testing.assert_allclose(probability.sum(axis=1), 1.0)
        np.testing.assert_allclose(overround, (1 / odds).sum(axis=1) - 1)
        self.assertTrue((probability > 0).all())

    def test_bet_selection_does_not_use_actual_outcome(self):
        original = select_value_bets(
            self.frame,
            "full",
            CONFIG["primary_edge_threshold"],
            CONFIG["primary_strategy"],
        )
        changed = self.frame.copy()
        changed["target"] = np.roll(changed["target"].to_numpy(), 1)
        counterfactual = select_value_bets(
            changed,
            "full",
            CONFIG["primary_edge_threshold"],
            CONFIG["primary_strategy"],
        )
        columns = [*KEYS, "selection", "model_probability", "early_odds", "edge"]
        pd.testing.assert_frame_equal(original[columns], counterfactual[columns])

    def test_primary_strategy_obeys_frozen_rule_and_settlement(self):
        primary = self.bets[self.bets["strategy"] == CONFIG["primary_strategy"]]
        self.assertEqual(len(primary), 2208)
        self.assertFalse(primary.duplicated(KEYS).any())
        self.assertTrue((primary["edge"] >= CONFIG["primary_edge_threshold"] - 1e-12).all())
        expected_profit = np.where(
            primary["selection"] == primary["target"],
            primary["early_odds"] - 1,
            -1,
        )
        np.testing.assert_allclose(primary["profit"], expected_profit)

    def test_primary_result_is_negative_without_threshold_cherry_picking(self):
        primary = self.metrics.set_index("strategy").loc[CONFIG["primary_strategy"]]
        self.assertAlmostEqual(primary["profit"], -237.26, places=2)
        self.assertAlmostEqual(primary["roi"], -0.107455, places=6)
        self.assertLess(primary["roi_ci95_high"], 0)
        expected = {
            "full_value_0pct",
            "full_value_2p5pct",
            "full_value_5pct",
            "full_value_10pct",
            "baseline_value_0pct",
            "baseline_value_2p5pct",
            "baseline_value_5pct",
            "baseline_value_10pct",
        }
        self.assertTrue(expected.issubset(set(self.metrics["strategy"])))
        self.assertTrue(
            (self.metrics[self.metrics["strategy"].isin(expected)]["roi"] < 0).all()
        )

    def test_closing_market_outperforms_full_on_log_loss(self):
        comparison = pd.read_csv(
            ROOT / "results/market_backtest/benchmark_comparisons.csv"
        )
        row = comparison[
            (comparison["scope"] == "overall")
            & (comparison["comparison"] == "full_minus_closing_market")
        ].iloc[0]
        self.assertGreater(row["delta_log_loss"], 0)
        self.assertGreater(row["ci95_low"], 0)
        self.assertFalse(bool(row["criterion_met"]))

    def test_run_manifest_points_to_frozen_protocol(self):
        run = json.loads(
            (ROOT / "results/market_backtest/run.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (ROOT / "data/market_odds_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(run["protocol_commit"], PROTOCOL_COMMIT)
        self.assertEqual(run["coverage"]["coverage"], 1.0)
        self.assertFalse(run["real_money_used"])
        self.assertFalse(run["models_retrained"])
        self.assertEqual(manifest["fixture_audit"]["status"], "exact_match")


if __name__ == "__main__":
    unittest.main()
