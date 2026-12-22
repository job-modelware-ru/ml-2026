import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dynamic_xg_experiment import CLASSES, KEYS, RATINGS, ROOT, build_ratings


class DynamicXGTests(unittest.TestCase):
    @staticmethod
    def matches():
        return pd.DataFrame([
            ('epl','2025-01-01','A','B',3.,1.2),
            ('epl','2025-01-01','C','D',1.5,1.2),
            ('laliga','2025-01-02','A','B',1.5,1.2),
            ('epl','2025-01-02','A','B',1.5,1.2),
        ],columns=['league','date','home','away','home_xg','away_xg']).assign(
            season='2024-2025',date=lambda f:pd.to_datetime(f.date))

    def test_rating_updates_attack_and_opponent_defence_after_entire_day(self):
        fixtures = self.matches()
        before = build_ratings(fixtures,.05)
        fixtures.loc[0,'home_xg'] = 1.5
        neutral = build_ratings(fixtures,.05)
        first = before.date==pd.Timestamp('2025-01-01')
        pd.testing.assert_frame_equal(before.loc[first,RATINGS],neutral.loc[first,RATINGS])
        spanish = before.league=='laliga'
        pd.testing.assert_frame_equal(before.loc[spanish,RATINGS],neutral.loc[spanish,RATINGS])
        next_game = (~first & ~spanish)
        row = before.loc[next_game].iloc[0]
        self.assertAlmostEqual(row.home_attack,.05 * 2**(-1/730))
        self.assertEqual(row.away_vulnerability,row.home_attack)
        self.assertEqual(row.away_attack,0.)
        self.assertGreater(row.home_expected_xg,1.5)

    def test_missing_xg_cannot_update_either_side(self):
        fixtures = self.matches()
        fixtures.loc[0,'away_xg'] = np.nan
        result = build_ratings(fixtures,.1)
        row = result[(result.league=='epl') & (result.date==pd.Timestamp('2025-01-02'))].iloc[0]
        np.testing.assert_allclose(row[RATINGS].to_numpy(dtype=float),[0,0,0,0,1.5,1.2])

    def test_reported_comparison_matches_old_forecasts_and_prior_choices(self):
        out = ROOT/'results/dynamic_xg'
        pred = pd.read_csv(out/'predictions.csv').set_index(KEYS).sort_index()
        old = pd.read_csv(ROOT/'results/market_gap/predictions.csv')
        old = old[old.model=='ensemble'].set_index(KEYS).sort_index()
        pd.testing.assert_series_equal(pred.target,old.target)
        np.testing.assert_array_equal(pred[[f'old_{c}' for c in CLASSES]],old[CLASSES])
        selection = pd.read_csv(out/'selection.csv')
        for season,rows in selection.groupby('season'):
            selected = rows[rows.selected].iloc[0]
            self.assertAlmostEqual(selected.validation_log_loss, rows.validation_log_loss.min())
            forecasts = pred.xs(season,level='season')
            self.assertTrue((forecasts.eta==selected.eta).all())
            p,q = [forecasts[[f'{name}_{c}' for c in CLASSES]].to_numpy() for name in ['logistic','score']]
            np.testing.assert_allclose(forecasts[[f'dynamic_{c}' for c in CLASSES]],(1-selected.score_weight)*p+selected.score_weight*q)
