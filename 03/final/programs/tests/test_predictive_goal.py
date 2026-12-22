import importlib.util
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
AVAILABLE=importlib.util.find_spec('catboost') is not None
if AVAILABLE:
    from predictive_goal import integrate_rates,collect_moments
    from advanced_experiment import goal_probabilities


@unittest.skipUnless(AVAILABLE,'Install requirements-catboost.txt')
class PredictiveGoalTests(unittest.TestCase):
    def test_zero_covariance_and_small_variance_limit(self):
        mean=np.log(np.array([[1.5,1.2],[3.,.3]]));zero=np.zeros((2,2,2))
        expected=goal_probabilities(np.exp(mean[:,0]),np.exp(mean[:,1]))
        np.testing.assert_allclose(integrate_rates(mean,zero),expected,atol=1e-14)
        np.testing.assert_allclose(integrate_rates(mean,zero+np.eye(2)[None,:,:]*1e-10),expected,atol=1e-9)

    def test_correlation_swap_symmetry_and_normalization(self):
        mean=np.log(np.array([[1.4,1.4],[2.,.8]]))
        cov=np.array([[[.15,.12],[.12,.15]],[[.08,-.03],[-.03,.12]]])
        p=integrate_rates(mean,cov,13);swapped=integrate_rates(mean[:,::-1],cov[:,::-1,::-1],13)
        np.testing.assert_allclose(p,swapped[:,::-1],atol=1e-12)
        np.testing.assert_allclose(p.sum(1),1)
        negative=cov.copy();negative[0,0,1]=negative[0,1,0]=-.12
        pn=integrate_rates(mean,negative,13)
        self.assertGreater(p[0,1],pn[0,1])
        with self.assertRaises(ValueError):integrate_rates(mean,-np.eye(2)[None,:,:].repeat(2,axis=0))

    def test_moments_are_independent_of_current_and_future_observations(self):
        n=5
        data=pd.DataFrame(dict(league=['x']*n,season=['2020-2021']*n,
            date=pd.to_datetime(['2020-08-01','2020-08-02','2020-08-02','2020-08-03','2020-08-04']),
            home=['a','a','a','b','a'],away=['b','c','d','a','c'],home_xg=[1.5]*n,away_xg=[.8]*n,
            home_goals=[1]*n,away_goals=[0]*n,market_log_home_rate=[np.log(1.5)]*n,
            market_log_away_rate=[np.log(1.2)]*n,inverse_valid=[True]*n))
        config=dict(process=.1,market_noise=.08,xg_weight=2.,conversion_std=.15,venue_std=.15,goal_weight=.5)
        before=collect_moments(data,config);changed=data.copy();mask=changed.date>=pd.Timestamp('2020-08-02')
        changed.loc[mask,['home_xg','away_xg','home_goals','away_goals']]=[4.,.1,5,0]
        changed.loc[mask,['market_log_home_rate','market_log_away_rate']]=[np.log(.3),np.log(3.)]
        after=collect_moments(changed,config)
        pd.testing.assert_frame_equal(before.iloc[:3],after.iloc[:3])
        self.assertFalse(np.allclose(before.iloc[3:].log_home_rate,after.iloc[3:].log_home_rate))

    def test_saved_selection_and_probability_integrity(self):
        out=ROOT/'results/predictive_goal'
        if not (out/'metrics.csv').exists():self.skipTest('Full run not complete')
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in ['predictive','point_control','pure_predictive']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all());np.testing.assert_allclose(q.sum(1),1)
        settings=json.loads((out/'selection.json').read_text())
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),408)
        for s in settings:
            self.assertLess(s['validation_end'],s['season'][:4]+'-07-01')
            g=tuning[tuning.season==s['season']]
            self.assertEqual(int(g.selected.sum()),1)
            if not s['precision_fallback']:
                self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
