import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


class XgTargetSearchTests(unittest.TestCase):
    def test_saved_forecasts_temporal_boundaries_and_selection(self):
        out=ROOT/'results/xg_target_search'
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        for name in ['xg_search','xg_score']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(p).all() and (p>0).all())
            np.testing.assert_allclose(p.sum(1),1)
        fits=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        for filename in ['tuning.csv','ensemble_tuning.csv']:
            for _,g in pd.read_csv(out/filename).groupby('season'):
                self.assertEqual(int(g.selected.sum()),1)
                self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
