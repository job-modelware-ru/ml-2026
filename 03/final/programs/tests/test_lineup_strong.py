import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from lineup_strong_experiment import CLASSES, GROUPS, KEYS, PLAYER, ROOT, ROTATION, align


class LineupStrongTests(unittest.TestCase):
    def test_align_rejects_same_outcome_with_mismatched_score(self):
        row = dict(league='epl', season='2024-2025', date=pd.Timestamp('2025-05-01'),
                   home='A', away='B', home_goals=1, away_goals=0, target='H')
        team = pd.DataFrame([{**row, **dict.fromkeys(GROUPS['strong'], 0.)}])
        lineup = pd.DataFrame([{**row, **dict.fromkeys(PLAYER + ROTATION, 0.), 'lineup_complete':True}])
        self.assertEqual(len(align(team,lineup)), 1)
        lineup.loc[0,'home_goals'] = 2
        with self.assertRaisesRegex(ValueError,'home_goals'):
            align(team,lineup)

    def test_temporal_splits_and_matched_predictions(self):
        out = ROOT/'results/lineups_strong'
        splits = pd.read_csv(out/'splits.csv').set_index(['test_season','part'])
        tuning = pd.read_csv(out/'tuning.csv')
        pred = pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(tuning),27)
        for (_, _), candidates in tuning.groupby(['test_season','model']):
            self.assertEqual(int(candidates.selected.sum()),1)
            self.assertEqual(candidates[candidates.selected].validation_log_loss.iloc[0],candidates.validation_log_loss.min())
        for season in splits.index.get_level_values(0).unique():
            f,v,t = [splits.loc[season,name] for name in ['fit','validation','test']]
            self.assertLess(f.end,v.start)
            self.assertLess(v.end,t.start)
            self.assertEqual(t.n,1066)
        base = pred[pred.model=='strong'].set_index(KEYS).sort_index()
        self.assertEqual(len(base),3198)
        for name in GROUPS:
            rows = pred[pred.model==name].set_index(KEYS).sort_index()
            pd.testing.assert_series_equal(rows.target,base.target)
            p = rows[CLASSES].to_numpy()
            np.testing.assert_allclose(p.sum(axis=1),1.)
            ix = np.array([CLASSES.index(t) for t in rows.target])
            k = np.arange(len(ix))
            delta = np.log(base[CLASSES].to_numpy()[k,ix]) - np.log(p[k,ix])
            np.testing.assert_allclose(rows.delta_log_loss,delta,atol=1e-12)
