import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from advanced_experiment import reliability
from confirmatory_experiment import CONFIG, paired_comparison
from draw_experiment import evaluate
from experiment import CLASSES, FEATURES, make_features


class ConfirmatoryExperimentTests(unittest.TestCase):
    def test_same_day_and_future_results_do_not_change_features(self):
        historical = pd.read_csv(ROOT / "data/league_matches.csv", parse_dates=["date"])
        confirmatory = pd.read_csv(ROOT / "data/confirmatory_matches.csv", parse_dates=["date"])
        for league in CONFIG["leagues"]:
            raw = pd.concat(
                [historical[historical.league == league], confirmatory[confirmatory.league == league]],
                ignore_index=True,
            ).sort_values(["date", "home", "away"]).reset_index(drop=True)
            cutoff = raw[raw.season == CONFIG["evaluation_season"]].date.min()
            base = make_features(raw.copy())
            changed = raw.copy()
            changed.loc[changed.date >= cutoff, "home_goals"] += 10
            altered = make_features(changed)
            mask = base.date == cutoff
            np.testing.assert_allclose(base.loc[mask, FEATURES], altered.loc[mask, FEATURES])

    def test_saved_split_and_tuning_are_chronological(self):
        output = ROOT / "results/confirmatory_2025_26"
        tuning = pd.read_csv(output / "tuning.csv")
        selected = tuning[tuning.selected]
        self.assertEqual(len(selected), 1)
        self.assertEqual(
            float(selected.iloc[0].validation_log_loss),
            float(tuning.validation_log_loss.min()),
        )
        splits = pd.read_csv(output / "splits.csv")
        self.assertEqual(set(splits.league), set(CONFIG["leagues"]))
        self.assertEqual(splits.n_test.sum(), 686)
        for row in splits.itertuples():
            self.assertLess(row.source_train_max_date, row.test_min_date)
            self.assertLess(row.local_train_max_date, row.test_min_date)
            self.assertEqual(float(row.selected_C), float(selected.iloc[0].C))

    def test_saved_metrics_match_predictions(self):
        output = ROOT / "results/confirmatory_2025_26"
        metrics = pd.read_csv(output / "metrics.csv")
        predictions = pd.read_csv(output / "predictions.csv")
        self.assertEqual(len(metrics), 4)
        self.assertEqual(len(predictions), 1372)
        for (league, model), group in predictions.groupby(["league", "model"]):
            row = metrics[(metrics.league == league) & (metrics.model == model)].iloc[0]
            probability = group[CLASSES].to_numpy()
            np.testing.assert_allclose(probability.sum(axis=1), 1)
            calculated = evaluate(group.target, probability, group.decision.to_numpy())
            _, ece = reliability(group.target, probability)
            for name in ["log_loss", "brier", "accuracy", "macro_f1", "recall_D"]:
                self.assertAlmostEqual(float(row[name]), float(calculated[name]), places=12)
            self.assertAlmostEqual(float(row.ece_macro), ece, places=12)

    def test_primary_comparison_reproduces_from_predictions(self):
        output = ROOT / "results/confirmatory_2025_26"
        predictions = pd.read_csv(output / "predictions.csv")
        saved = pd.read_csv(output / "comparison.csv").sort_values("scope").reset_index(drop=True)
        calculated = paired_comparison(predictions).sort_values("scope").reset_index(drop=True)
        self.assertEqual(saved.scope.tolist(), calculated.scope.tolist())
        np.testing.assert_allclose(
            saved[["delta", "ci95_low", "ci95_high"]],
            calculated[["delta", "ci95_low", "ci95_high"]],
            rtol=0,
            atol=1e-14,
        )
        self.assertEqual(saved.primary.tolist(), calculated.primary.tolist())
        self.assertEqual(
            saved.hypothesis_supported.tolist(), calculated.hypothesis_supported.tolist()
        )


if __name__ == "__main__":
    unittest.main()
