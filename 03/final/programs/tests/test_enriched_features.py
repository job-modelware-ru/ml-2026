import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enriched_features_experiment import (
    CONTEXT_FEATURES,
    XG_FEATURES,
    make_enriched_features,
)
from experiment import FEATURES, make_features


def synthetic_matches() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "league": "test",
            "season": ["2019-2020"] * 3 + ["2020-2021"] * 3,
            "date": pd.to_datetime(
                ["2020-01-01", "2020-01-08", "2020-01-08", "2020-08-01", "2020-08-10", "2020-08-20"]
            ),
            "home": ["a", "a", "c", "a", "c", "d"],
            "away": ["b", "c", "b", "c", "a", "c"],
            "home_goals": [1, 2, 0, 1, 0, 2],
            "away_goals": [0, 1, 0, 1, 2, 1],
            "home_xg": [1.4, np.nan, 0.8, 1.2, 0.7, 1.5],
            "away_xg": [0.5, np.nan, 0.9, 1.0, 1.6, 0.8],
        }
    )
    frame["target"] = np.where(
        frame.home_goals > frame.away_goals,
        "H",
        np.where(frame.home_goals == frame.away_goals, "D", "A"),
    )
    return frame


class EnrichedFeatureTests(unittest.TestCase):
    def test_baseline_features_are_unchanged(self):
        raw = pd.read_csv(ROOT / "data/enriched_matches.csv", parse_dates=["date"])
        for _, league in raw.groupby("league"):
            league = league.sort_values(["date", "home", "away"]).reset_index(drop=True)
            expected = make_features(league.copy())
            actual = make_enriched_features(league.copy())
            pd.testing.assert_frame_equal(actual[FEATURES], expected[FEATURES])

    def test_current_day_and_future_values_cannot_change_features(self):
        raw = synthetic_matches()
        before = make_enriched_features(raw)
        changed = raw.copy()
        cutoff = pd.Timestamp("2020-01-08")
        mask = changed.date >= cutoff
        changed.loc[mask, "home_goals"] = 10
        changed.loc[mask, "away_goals"] = 9
        changed.loc[mask, "home_xg"] = 20
        changed.loc[mask, "away_xg"] = 19
        after = make_enriched_features(changed)
        frozen = before.date == cutoff
        pd.testing.assert_frame_equal(
            before.loc[frozen, FEATURES + XG_FEATURES + CONTEXT_FEATURES],
            after.loc[frozen, FEATURES + XG_FEATURES + CONTEXT_FEATURES],
        )
        self.assertFalse(
            np.allclose(
                before.loc[before.date > cutoff, FEATURES + XG_FEATURES],
                after.loc[after.date > cutoff, FEATURES + XG_FEATURES],
            )
        )

    def test_missing_xg_skips_history_update_but_score_does_not(self):
        result = make_enriched_features(synthetic_matches())
        row = result[result.date == pd.Timestamp("2020-08-01")].iloc[0]
        self.assertEqual(int(row.history_min), 2)
        self.assertEqual(int(row.xg_history_min), 1)
        self.assertAlmostEqual(float(row.xg_for_diff), 1.4 - 0.8)
        self.assertAlmostEqual(float(row.xg_against_diff), 0.5 - 0.9)

    def test_schedule_and_promoted_features_use_past_league_matches(self):
        result = make_enriched_features(synthetic_matches())
        same_day = result[result.date == pd.Timestamp("2020-01-08")]
        a_home = same_day[same_day.home == "a"].iloc[0]
        c_home = same_day[same_day.home == "c"].iloc[0]
        self.assertEqual(int(a_home.home_rest_days), 7)
        self.assertEqual(int(a_home.away_rest_days), 30)
        self.assertEqual(int(a_home.home_matches_14d), 1)
        self.assertEqual(int(c_home.away_matches_14d), 1)
        self.assertEqual(int(c_home.home_matches_14d), 0)
        first_season = result[result.season == "2019-2020"]
        self.assertEqual(int(first_season[["home_promoted", "away_promoted"]].to_numpy().sum()), 0)
        second_season = result[result.season == "2020-2021"]
        self.assertEqual(int(second_season.home_promoted.sum()), 1)
        self.assertTrue((second_season.away_promoted == 0).all())


if __name__ == "__main__":
    unittest.main()
