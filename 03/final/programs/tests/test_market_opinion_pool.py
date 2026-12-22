import importlib.util
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import check_grad

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
AVAILABLE=importlib.util.find_spec('catboost') is not None
if AVAILABLE:from market_opinion_pool import objective,combine,fit,MEMBERS


@unittest.skipUnless(AVAILABLE,'Install requirements-catboost.txt')
class MarketPoolTests(unittest.TestCase):
    def test_gradients_for_both_pooling_rules(self):
        rng=np.random.default_rng(42);experts=rng.dirichlet([2,3,4],size=(12,5));target=rng.dirichlet([2,3,4],size=12)
        w=np.array([.1,.2,.3,.15,.25])
        for pool in ['arithmetic','geometric']:
            error=check_grad(lambda v:objective(v,experts,target,pool,.9,.1)[0],lambda v:objective(v,experts,target,pool,.9,.1)[1],w)
            self.assertLess(error,1e-6)

    def test_soft_teacher_fit_and_label_free_prediction(self):
        rng=np.random.default_rng(42);experts=rng.dirichlet([2,3,4],size=(30,5));target=experts[:,0,:]
        config=dict(pool='arithmetic',temperature=1.,penalty=0.)
        w=fit(experts,target,config)
        self.assertGreater(w[0],.999);self.assertTrue((w>=0).all());self.assertAlmostEqual(w.sum(),1)
        p=combine(experts,w,'arithmetic',1.);np.testing.assert_allclose(p.sum(axis=1),1)

    def test_saved_selection_and_probability_integrity(self):
        out=ROOT/'results/market_opinion_pool'
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),75)
        for _,g in tuning.groupby('season'):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
            np.testing.assert_allclose(g[[f'weight_{m}' for m in MEMBERS]].sum(axis=1),1)
        p=pred[['ensemble_A','ensemble_D','ensemble_H']].to_numpy()
        self.assertTrue(np.isfinite(p).all() and (p>0).all());np.testing.assert_allclose(p.sum(1),1)
