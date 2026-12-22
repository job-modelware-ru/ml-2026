import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from market_conflict_atlas import (
    KEYS,
    PREOUTCOME_COLUMNS,
    PROTOCOL_COMMIT,
    attach_outcomes,
    build_decision_matrix,
    calculate_preoutcome_signals,
    load_inputs,
)


class MarketConflictAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = load_inputs()
        cls.frame = attach_outcomes(calculate_preoutcome_signals(cls.inputs))
        cls.metrics = pd.read_csv(
            ROOT / "results/market_conflicts/conflict_metrics.csv"
        )
        cls.bet_metrics = pd.read_csv(
            ROOT / "results/market_conflicts/bet_metrics.csv"
        )

    def test_decision_conflicts_have_an_exhaustive_resolution(self):
        conflicts = self.frame[self.frame["decision_conflict"]]
        self.assertEqual(len(conflicts), 376)
        counts = conflicts["conflict_resolution"].value_counts().to_dict()
        self.assertEqual(
            counts,
            {"market_right": 151, "third_outcome": 114, "model_right": 111},
        )
        self.assertEqual(sum(counts.values()), len(conflicts))

    def test_preoutcome_signals_do_not_change_with_shuffled_results(self):
        original = calculate_preoutcome_signals(self.inputs)
        changed = self.inputs.copy()
        changed["target"] = np.roll(changed["target"].to_numpy(), 1)
        counterfactual = calculate_preoutcome_signals(changed)
        columns = [*KEYS, *PREOUTCOME_COLUMNS]
        pd.testing.assert_frame_equal(original[columns], counterfactual[columns])

    def test_decision_matrix_contains_every_match(self):
        matrix = build_decision_matrix(self.frame)
        self.assertEqual(len(matrix), 9)
        self.assertEqual(int(matrix["n_matches"].sum()), 3198)
        self.assertEqual(
            int(matrix.loc[matrix["decision_conflict"], "n_matches"].sum()), 376
        )

    def test_primary_policy_is_reproduced_without_changes(self):
        bets = self.frame[self.frame["primary_bet"]]
        self.assertEqual(len(bets), 2208)
        self.assertAlmostEqual(float(bets["bet_profit"].sum()), -237.26, places=2)
        self.assertAlmostEqual(float(bets["bet_profit"].mean()), -0.107455, places=6)
        self.assertEqual(int(bets["bet_conflict"].sum()), 1419)

    def test_bet_conflict_is_distinct_from_decision_conflict(self):
        overlap = self.frame[self.frame["primary_bet"]]["conflict_overlap"].value_counts()
        self.assertEqual(int(overlap["bet_only"]), 1076)
        self.assertEqual(int(overlap["both"]), 343)
        self.assertEqual(int(overlap["neither"]), 789)
        self.assertNotIn("decision_only", overlap.index)

    def test_strongest_decision_conflicts_favor_the_market(self):
        q4 = self.metrics[
            (self.metrics["axis"] == "conflict_strength_quartile")
            & (self.metrics["value"] == "Q4")
        ].iloc[0]
        self.assertEqual(int(q4["n_matches"]), 94)
        self.assertGreater(q4["early_market_accuracy"], q4["full_accuracy"])
        self.assertGreater(q4["delta_ci95_low"], 0)
        self.assertGreater(q4["market_right_share"], 0.5)

    def test_conflict_bets_are_worse_than_agreement_bets(self):
        selected = self.bet_metrics[self.bet_metrics["axis"] == "bet_conflict"].set_index(
            "value"
        )
        self.assertEqual(int(selected.loc["conflict", "n_bets"]), 1419)
        self.assertEqual(int(selected.loc["agreement", "n_bets"]), 789)
        self.assertLess(selected.loc["conflict", "roi"], selected.loc["agreement", "roi"])
        self.assertLess(selected.loc["conflict", "roi_ci95_high"], 0)

    def test_run_manifest_points_to_frozen_protocol(self):
        run = json.loads(
            (ROOT / "results/market_conflicts/run.json").read_text(encoding="utf-8")
        )
        self.assertEqual(run["protocol_commit"], PROTOCOL_COMMIT)
        self.assertFalse(run["models_retrained"])
        self.assertFalse(run["betting_policy_changed"])
        self.assertEqual(run["decision_conflicts"], 376)
        self.assertEqual(run["primary_bet_conflicts"], 1419)


if __name__ == "__main__":
    unittest.main()
