import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from temporal_stacking import weight_objective,fit_weights


class TemporalStackingTests(unittest.TestCase):
    def test_gradient_and_convex_weights(self):
        p=np.array([[.8,.2],[.7,.3],[.9,.1]])
        w=np.array([.4,.6])
        error=check_grad(lambda x:weight_objective(x,p,.1)[0],lambda x:weight_objective(x,p,.1)[1],w)
        self.assertLess(error,1e-6)
        forecasts=np.array([[[.8,.1,.1],[.2,.4,.4]],[[.1,.8,.1],[.4,.2,.4]]])
        weights=fit_weights(forecasts,np.array([0,1]),0.)
        self.assertAlmostEqual(weights.sum(),1)
        self.assertTrue((weights>=0).all())
        self.assertGreater(weights[0],.99)

    def test_saved_splits_and_forecasts(self):
        out=ROOT/'results/temporal_stacking'
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in ['stacked','uniform']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all())
            np.testing.assert_allclose(q.sum(1),1)
        f=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(f.train_end)<pd.to_datetime(f.cutoff)).all())
        t=pd.read_csv(out/'tuning.csv')
        self.assertTrue((pd.to_datetime(t.early_end)<pd.to_datetime(t.late_start)).all())
        for _,g in t.groupby('season'):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].late_validation_log_loss.iloc[0],g.late_validation_log_loss.min())
        w=pd.read_csv(out/'weights.csv')
        np.testing.assert_allclose(w.groupby('season').weight.sum(),1)
