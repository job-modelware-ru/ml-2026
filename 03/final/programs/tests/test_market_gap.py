import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from market_gap_experiment import CLASSES, KEYS, MARKET, ROOT, benchmark_join


class MarketGapTests(unittest.TestCase):
    def test_market_join_rejects_disagreeing_target(self):
        pred = pd.DataFrame([dict(league='epl',season='2024-2025',date='2025-01-01',home='A',away='B',target='H')])
        market = pred.assign(target='D', **dict(zip(MARKET,[.2,.3,.5])))
        with self.assertRaisesRegex(ValueError,'do not align'):
            benchmark_join(pred,market)

    def test_saved_ensemble_uses_only_two_model_predictions_and_prior_weight(self):
        out = ROOT/'results/market_gap'
        pred = pd.read_csv(out/'predictions.csv')
        tuning = pd.read_csv(out/'tuning.csv')
        splits = pd.read_csv(out/'splits.csv').set_index(['season','part'])
        self.assertEqual(len(pred),3198*3)
        self.assertFalse(pred.duplicated(KEYS+['model']).any())
        for season,group in pred.groupby('season'):
            fit,val,test = [splits.loc[season,p] for p in ['fit','validation','test']]
            self.assertLess(fit.end,val.start)
            self.assertLess(val.end,test.start)
            rows = tuning[(tuning.season==season) & (tuning.parameter=='score_weight')]
            w = rows[rows.selected].iloc[0]
            self.assertEqual(w.validation_log_loss,rows.validation_log_loss.min())
            base = group[group.model=='logistic'].set_index(KEYS).sort_index()
            score = group[group.model=='score'].set_index(KEYS).reindex(base.index)
            ensemble = group[group.model=='ensemble'].set_index(KEYS).reindex(base.index)
            np.testing.assert_allclose(ensemble[CLASSES],(1-w.value)*base[CLASSES]+w.value*score[CLASSES],atol=1e-12)
            np.testing.assert_allclose(ensemble[CLASSES].sum(axis=1),1.)
