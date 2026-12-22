import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from advanced_experiment import reliability
from draw_experiment import evaluate
from enriched_features_experiment import CLASSES, CONFIG, GROUPS, paired_comparisons


class EnrichedResultTests(unittest.TestCase):
    output = ROOT / "results/enriched_features"

    def test_expected_evaluation_counts_and_selected_tuning(self):
        tuning = pd.read_csv(self.output / "tuning.csv")
        splits = pd.read_csv(self.output / "splits.csv")
        metrics = pd.read_csv(self.output / "metrics.csv")
        predictions = pd.read_csv(self.output / "predictions.csv")
        self.assertEqual(len(tuning), 108)
        self.assertEqual(len(splits), 9)
        self.assertEqual(len(metrics), 36)
        self.assertEqual(len(predictions), 12792)
        self.assertEqual(
            len(predictions[["league", "season", "date", "home", "away"]].drop_duplicates()),
            3198,
        )
        selected = tuning[tuning.selected]
        self.assertEqual(len(selected), 36)
        for _, group in tuning.groupby(["league", "test_season", "group"]):
            chosen = group[group.selected]
            self.assertEqual(len(chosen), 1)
            expected = group.sort_values(["validation_log_loss", "C"]).iloc[0]
            self.assertEqual(float(chosen.iloc[0].C), float(expected.C))
        self.assertEqual(set(metrics.model), set(GROUPS))

    def test_all_saved_splits_are_chronological(self):
        splits = pd.read_csv(self.output / "splits.csv")
        self.assertEqual(set(splits.league), set(CONFIG["leagues"]))
        self.assertEqual(set(splits.test_season), set(CONFIG["test_seasons"]))
        self.assertEqual(int(splits.n_test.sum()), 3198)
        for row in splits.itertuples():
            self.assertLess(row.fit_max_date, row.validation_min_date)
            self.assertLess(row.validation_max_date, row.test_min_date)

    def test_saved_metrics_reproduce_from_predictions(self):
        metrics = pd.read_csv(self.output / "metrics.csv")
        predictions = pd.read_csv(self.output / "predictions.csv")
        for (league, season, model), group in predictions.groupby(["league", "season", "model"]):
            saved = metrics[
                (metrics.league == league)
                & (metrics.season == season)
                & (metrics.model == model)
            ].iloc[0]
            probability = group[CLASSES].to_numpy()
            np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-12)
            calculated = evaluate(group.target, probability, group.decision.to_numpy())
            _, ece = reliability(group.target, probability, CONFIG["calibration_bins"])
            for name in ["log_loss", "brier", "accuracy", "macro_f1", "recall_D"]:
                self.assertAlmostEqual(float(saved[name]), float(calculated[name]), places=12)
            self.assertAlmostEqual(float(saved.ece_macro), ece, places=12)

    def test_bootstrap_and_primary_metadata_reproduce_exactly(self):
        predictions = pd.read_csv(self.output / "predictions.csv")
        saved = pd.read_csv(self.output / "comparisons.csv").sort_values(
            ["candidate", "scope"]
        ).reset_index(drop=True)
        calculated = paired_comparisons(predictions).sort_values(
            ["candidate", "scope"]
        ).reset_index(drop=True)
        self.assertEqual(saved[["candidate", "scope"]].values.tolist(), calculated[["candidate", "scope"]].values.tolist())
        columns = [
            "delta", "ci95_low", "ci95_high", "ci_bonferroni_low", "ci_bonferroni_high"
        ]
        np.testing.assert_allclose(saved[columns], calculated[columns], rtol=0, atol=1e-14)
        self.assertEqual(saved.primary.tolist(), calculated.primary.tolist())
        self.assertEqual(
            saved.hypothesis_supported.tolist(), calculated.hypothesis_supported.tolist()
        )
        primary = calculated[calculated.primary].iloc[0]
        run = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            run["primary_result"]["delta_log_loss_xg_minus_baseline"],
            float(primary.delta),
            places=14,
        )
        self.assertEqual(
            run["primary_result"]["hypothesis_supported"],
            bool(primary.hypothesis_supported),
        )


if __name__ == "__main__":
    unittest.main()
