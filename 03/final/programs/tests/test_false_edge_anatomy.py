import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from false_edge_anatomy import (
    CONFIG,
    KEYS,
    PREOUTCOME_COLUMNS,
    PROTOCOL_COMMIT,
    attach_outcomes,
    calculate_preoutcome_signals,
    load_inputs,
)


class FalseEdgeAnatomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = load_inputs()
        cls.signals = calculate_preoutcome_signals(cls.inputs)
        cls.frame = attach_outcomes(cls.signals)
        cls.primary = cls.frame[cls.frame["full_policy_eligible"]]
        cls.metrics = pd.read_csv(
            ROOT / "results/false_edge_anatomy/anatomy_metrics.csv"
        )
        cls.policies = pd.read_csv(
            ROOT / "results/false_edge_anatomy/counterfactual_policies.csv"
        )

    def test_all_four_probability_sets_align(self):
        self.assertEqual(len(self.inputs), 3198)
        self.assertFalse(self.inputs.duplicated(KEYS).any())
        for model in ["baseline", "xg", "context", "full"]:
            probability = self.inputs[
                [f"{model}_p_{label}" for label in ["A", "D", "H"]]
            ].to_numpy()
            self.assertTrue(np.isfinite(probability).all())
            self.assertTrue((probability > 0).all())
            np.testing.assert_allclose(probability.sum(axis=1), 1.0)

    def test_preoutcome_attribution_ignores_match_result(self):
        changed = self.inputs.copy()
        changed["target"] = np.roll(changed["target"].to_numpy(), 1)
        counterfactual = calculate_preoutcome_signals(changed)
        columns = [*KEYS, *PREOUTCOME_COLUMNS]
        pd.testing.assert_frame_equal(self.signals[columns], counterfactual[columns])

    def test_shapley_probabilities_reconstruct_full(self):
        reconstructed = (
            self.frame["baseline_probability_for_full_selection"]
            + self.frame["shapley_xg_probability"]
            + self.frame["shapley_context_probability"]
        )
        np.testing.assert_allclose(
            reconstructed,
            self.frame["full_probability_for_full_selection"],
            atol=CONFIG["identity_tolerance"],
        )

    def test_components_reconstruct_every_full_edge(self):
        components = self.frame[
            [
                "edge_component_market_tax",
                "edge_component_baseline_divergence",
                "edge_component_xg",
                "edge_component_context",
            ]
        ].sum(axis=1)
        np.testing.assert_allclose(
            components,
            self.frame["full_policy_edge"],
            atol=CONFIG["identity_tolerance"],
        )

    def test_full_policy_exactly_reproduces_frozen_bets(self):
        self.assertEqual(len(self.primary), 2208)
        self.assertAlmostEqual(float(self.primary["profit"].sum()), -237.26, places=2)
        self.assertTrue(
            (
                self.primary["full_policy_selection"]
                == self.primary["frozen_selection"]
            ).all()
        )
        np.testing.assert_allclose(
            self.primary["full_policy_edge"], self.primary["frozen_edge"]
        )

    def test_bet_only_population_is_preserved(self):
        self.assertEqual(
            int((self.primary["conflict_overlap"] == "bet_only").sum()), 1076
        )

    def test_edge_origins_are_exhaustive(self):
        expected = {
            "baseline_carried",
            "xg_only_path",
            "context_only_path",
            "both_single_paths",
            "joint_or_switch",
        }
        self.assertEqual(set(self.primary["edge_origin"]), expected)
        self.assertEqual(int(self.primary["edge_origin"].value_counts().sum()), 2208)

    def test_all_counterfactual_policies_are_negative(self):
        self.assertEqual(set(self.policies["model"]), {"baseline", "xg", "context", "full"})
        self.assertTrue((self.policies["roi"] < 0).all())
        self.assertTrue((self.policies["roi_ci95_high"] < 0).all())
        full = self.policies.set_index("model").loc["full"]
        self.assertEqual(int(full["n_bets"]), 2208)
        self.assertAlmostEqual(float(full["profit"]), -237.26, places=2)

    def test_claimed_edge_optimism_is_not_zero(self):
        overall = self.metrics[
            (self.metrics["universe"] == "primary")
            & (self.metrics["axis"] == "overall")
        ].iloc[0]
        self.assertGreater(overall["average_claimed_edge"], 0)
        self.assertLess(overall["roi"], 0)
        self.assertGreater(overall["edge_optimism_ci95_low"], 0)

    def test_run_manifest_points_to_frozen_protocol(self):
        run = json.loads(
            (ROOT / "results/false_edge_anatomy/run.json").read_text(encoding="utf-8")
        )
        self.assertEqual(run["protocol_commit"], PROTOCOL_COMMIT)
        self.assertFalse(run["models_retrained"])
        self.assertFalse(run["probabilities_recalibrated"])
        self.assertFalse(run["betting_policy_changed"])
        self.assertEqual(run["primary_bets"], 2208)
        self.assertEqual(run["bet_only_bets"], 1076)


if __name__ == "__main__":
    unittest.main()
