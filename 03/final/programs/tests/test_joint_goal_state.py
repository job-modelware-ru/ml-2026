import importlib.util
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import check_grad,minimize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
AVAILABLE=importlib.util.find_spec('catboost') is not None
if AVAILABLE:
    from advanced_experiment import goal_probabilities
    from market_implied_goals import inverse_market
    from joint_goal_state import laplace_objective,laplace_xg_update,joint_history


@unittest.skipUnless(AVAILABLE,'Install requirements-catboost.txt')
class JointGoalStateTests(unittest.TestCase):
    def test_inverse_poisson_roundtrip_and_invalid_prices(self):
        for home,away in [(1.5,1.2),(.3,3.5),(2.7,.4),(.25,.3),(4.,3.)]:
            q=goal_probabilities(home,away)[0];result=inverse_market(q)
            self.assertTrue(result['inverse_valid'])
            np.testing.assert_allclose(np.exp([result['market_log_home_rate'],result['market_log_away_rate']]),[home,away],atol=1e-7)
        with self.assertRaises(ValueError):inverse_market([0.,.5,.5])

    def test_laplace_gradient(self):
        eta=np.array([.3,-.5,.7]);prior=np.array([0.,0.,.2]);precision=np.array([[2.,.1,0.],[.1,1.,.1],[0.,.1,3.]])
        xg=np.array([0.,1.4,3.1]);weight=2.
        error=check_grad(lambda z:laplace_objective(z,prior,precision,xg,weight)[0],
                         lambda z:laplace_objective(z,prior,precision,xg,weight)[1],eta)
        self.assertLess(error,1e-6)

    def test_laplace_matches_full_latent_map_and_hessian(self):
        rng=np.random.default_rng(42);matrix=rng.normal(size=(5,5));covariance=.1*(matrix@matrix.T)+np.eye(5)*.1
        mean=rng.normal(size=5)*.1;design=rng.normal(size=(3,5));xg=np.array([0.,1.3,3.2]);weight=2.
        posterior,cov,info=laplace_xg_update(mean,covariance,design,xg,weight)
        precision=np.linalg.inv(covariance)
        def objective(state):
            eta=design@state;diff=state-mean
            value=.5*diff@precision@diff+weight*np.sum(np.exp(eta)-xg*eta)
            gradient=precision@diff+weight*design.T@(np.exp(eta)-xg)
            return value,gradient
        result=minimize(objective,mean,jac=True,method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-10,'maxiter':1000})
        np.testing.assert_allclose(posterior,result.x,atol=2e-7)
        expected_cov=np.linalg.inv(precision+weight*design.T@np.diag(np.exp(design@posterior))@design)
        np.testing.assert_allclose(cov,expected_cov,atol=2e-8)
        self.assertLess(info['gradient_max'],1e-5);self.assertGreater(np.linalg.eigvalsh(cov).min(),0)

    def test_zero_xg_weight_is_exact_noop(self):
        mean=np.zeros(3);cov=np.eye(3);design=np.ones((2,3))
        m,p,info=laplace_xg_update(mean,cov,design,np.array([0.,1.4]),0)
        np.testing.assert_array_equal(m,mean);np.testing.assert_array_equal(p,cov)
        self.assertEqual(info['iterations'],0)

    def fixtures(self):
        n=5
        return pd.DataFrame(dict(league=['x']*n,season=['2020-2021']*n,
            date=pd.to_datetime(['2020-08-01','2020-08-02','2020-08-02','2020-08-03','2020-08-04']),
            home=['a','a','a','b','a'],away=['b','c','d','a','c'],home_xg=[1.5]*n,away_xg=[.8]*n,
            market_log_home_rate=[np.log(1.5)]*n,market_log_away_rate=[np.log(1.2)]*n,inverse_valid=[True]*n,
            home_goals=[1]*n,away_goals=[0]*n,target=['H']*n))

    def test_whole_day_causality_for_prices_xg_and_results(self):
        data=self.fixtures();baseline,_=joint_history(data,.05,.4,8.)
        changed=data.copy();mask=changed.date>=pd.Timestamp('2020-08-02')
        changed.loc[mask,['home_xg','away_xg']]=[4.,.1]
        changed.loc[mask,['market_log_home_rate','market_log_away_rate']]=[np.log(.3),np.log(3.)]
        changed['target']='A';changed['home_goals']=0;changed['away_goals']=10
        altered,_=joint_history(changed,.05,.4,8.)
        pd.testing.assert_frame_equal(baseline.iloc[:3],altered.iloc[:3])
        self.assertFalse(np.allclose(baseline.iloc[3:].state_H,altered.iloc[3:].state_H))

    def test_price_only_ignores_xg_and_joint_skips_missing_pair(self):
        data=self.fixtures();altered=data.copy();altered[['home_xg','away_xg']]=[4.,.1]
        before,_=joint_history(data,.05,.4,0.)
        after,_=joint_history(altered,.05,.4,0.)
        pd.testing.assert_frame_equal(before,after)
        joint,_=joint_history(data,.05,.4,8.)
        moved,_=joint_history(altered,.05,.4,8.)
        self.assertFalse(np.allclose(joint.iloc[1:].state_H,moved.iloc[1:].state_H))
        data.loc[1,'home_xg']=np.nan
        _,audit=joint_history(data,.05,.4,8.,audit=True)
        self.assertEqual(audit[0]['n_xg_updates'],4)
        self.assertEqual(audit[0]['n_market_updates'],5)

    def test_saved_temporal_selection_and_numerical_quality(self):
        out=ROOT/'results/joint_goal_state'
        if not (out/'metrics.csv').exists():self.skipTest('Full run not complete')
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        for name in ['joint','controlled_no_xg','price_only']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(p).all() and (p>0).all());np.testing.assert_allclose(p.sum(axis=1),1)
        numerical=pd.read_csv(out/'numerical_audit.csv')
        self.assertEqual(len(numerical),108)
        self.assertGreater(numerical.covariance_min_eigenvalue.min(),-1e-9)
        self.assertLess(numerical.max_laplace_gradient.max(),1e-5)
        tuning=pd.read_csv(out/'tuning.csv')
        for (_,policy),g in tuning.groupby(['season','policy']):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
            if policy=='joint':self.assertTrue((g.xg_weight>0).all())
        for row in json.loads((out/'selection.json').read_text()):
            self.assertLess(row['validation_end'],row['season'][:4]+'-07-01')
        manifest=json.loads((ROOT/'data/market_implied_goals_manifest.json').read_text())
        self.assertEqual(manifest['n_invalid'],0);self.assertLess(manifest['max_probability_error'],1e-6)

    def test_expanded_range_selection_and_control(self):
        out=ROOT/'results/joint_goal_ranges'
        if not (out/'metrics.csv').exists():self.skipTest('Expanded run not complete')
        audit=pd.read_csv(out/'numerical_audit.csv')
        self.assertEqual(len(audit),360)
        self.assertGreater(audit.covariance_min_eigenvalue.min(),-1e-9)
        self.assertLess(audit.max_laplace_gradient.max(),1e-5)
        self.assertTrue((audit[audit.xg_weight==0].n_xg_updates==0).all())
        self.assertTrue((audit[audit.xg_weight>0].n_xg_updates>0).all())
        tuning=pd.read_csv(out/'tuning.csv')
        self.assertEqual(len(tuning),1800)
        for (_,policy),g in tuning.groupby(['season','policy']):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
            self.assertTrue((g.xg_weight>0).all() if policy=='joint' else (g.xg_weight==0).all())
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        self.assertFalse(pred.duplicated(['league','season','date','home','away']).any())
        for name in ['joint','controlled_no_xg','price_only']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(p).all() and (p>0).all());np.testing.assert_allclose(p.sum(axis=1),1)
