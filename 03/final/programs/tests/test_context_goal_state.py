import importlib.util
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
AVAILABLE=importlib.util.find_spec('catboost') is not None
if AVAILABLE:
    from context_goal_state import weighted_laplace,ContextGoalState,context_history


@unittest.skipUnless(AVAILABLE,'Install requirements-catboost.txt')
class ContextGoalTests(unittest.TestCase):
    def test_weighted_map_matches_independent_full_state_solver(self):
        rng=np.random.default_rng(12);matrix=rng.normal(size=(5,5));cov=.1*(matrix@matrix.T)+.2*np.eye(5)
        mean=rng.normal(size=5)*.1;design=rng.normal(size=(4,5));design=np.r_[design,design[:2]]
        y=np.array([0.,1.4,3.,2.,1.,2.]);w=np.array([2.,2.,.5,.5,.5,.5])
        actual,p,info=weighted_laplace(mean,cov,design,y,w);precision=np.linalg.inv(cov)
        def objective(m):
            eta=design@m;diff=m-mean
            return .5*diff@precision@diff+np.sum(w*(np.exp(eta)-y*eta)),precision@diff+design.T@(w*(np.exp(eta)-y))
        expected=minimize(objective,mean,jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-14,'gtol':1e-10})
        np.testing.assert_allclose(actual,expected.x,atol=2e-7)
        expected_cov=np.linalg.inv(precision+design.T@np.diag(w*np.exp(design@actual))@design)
        np.testing.assert_allclose(p,expected_cov,atol=1e-9)
        self.assertLess(info['residual'],1e-5)

    def test_venue_signs_and_conversion_only_affects_goal_design(self):
        state=ContextGoalState(.1,.08,2.,.15,.15,.5);state.register('a');state.register('b')
        a=state.teams['a'];state.mean[a+2]=.3;state.mean[a+4]=.4
        xg=state.design('a','b',False)@state.mean;goal=state.design('a','b',True)@state.mean
        self.assertAlmostEqual(xg[0],np.log(1.5)+.2);self.assertAlmostEqual(goal[0]-xg[0],.3)
        away=state.design('b','a',False)@state.mean
        self.assertAlmostEqual(away[1],np.log(1.2)-.2)

    def fixtures(self):
        n=5
        return pd.DataFrame(dict(league=['x']*n,season=['2020-2021']*n,
            date=pd.to_datetime(['2020-08-01','2020-08-02','2020-08-02','2020-08-03','2020-08-04']),
            home=['a','a','a','b','a'],away=['b','c','d','a','c'],home_xg=[1.5]*n,away_xg=[.8]*n,
            market_log_home_rate=[np.log(1.5)]*n,market_log_away_rate=[np.log(1.2)]*n,inverse_valid=[True]*n,
            home_goals=[1]*n,away_goals=[0]*n,target=['H']*n))

    def test_whole_day_causality_including_goals(self):
        data=self.fixtures();baseline,_=context_history(data,.1,.08,2.,.15,.15,.5)
        changed=data.copy();mask=changed.date>=pd.Timestamp('2020-08-02')
        changed.loc[mask,['home_xg','away_xg','home_goals','away_goals']]=[4.,.1,5,0]
        changed.loc[mask,['market_log_home_rate','market_log_away_rate']]=[np.log(.3),np.log(3.)];changed['target']='A'
        moved,_=context_history(changed,.1,.08,2.,.15,.15,.5)
        pd.testing.assert_frame_equal(baseline.iloc[:3],moved.iloc[:3])
        self.assertFalse(np.allclose(baseline.iloc[3:].state_H,moved.iloc[3:].state_H))

    def test_disabled_states_remain_zero_and_goals_can_be_ignored(self):
        data=self.fixtures();changed=data.copy();changed[['home_goals','away_goals']]=[5,0]
        before,audit=context_history(data,.1,.08,2.,0.,0.,0.,audit=True)
        after,_=context_history(changed,.1,.08,2.,0.,0.,0.)
        pd.testing.assert_frame_equal(before,after)
        cols=[c for c in before if '_goal_' in c or '_venue_' in c]
        np.testing.assert_array_equal(before[cols].to_numpy(),0.)
        self.assertEqual(audit[0]['n_goal_updates'],0)
        self.assertGreater(audit[0]['covariance_min_eigenvalue'],-1e-9)

    def test_saved_past_selection_and_numerical_quality(self):
        out=ROOT/'results/context_goal_state'
        if not (out/'metrics.csv').exists():self.skipTest('Full run not complete')
        audit=pd.read_csv(out/'numerical_audit.csv');self.assertEqual(len(audit),216)
        self.assertLess(audit.max_map_residual.max(),1e-5);self.assertGreater(audit.covariance_min_eigenvalue.min(),-1e-8)
        self.assertTrue((audit[audit.goal_weight==0].n_goal_updates==0).all())
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),1080)
        for (_,policy),g in tuning.groupby(['season','policy']):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
            self.assertTrue((g.conversion_std>0).all() if policy=='context' else (g.conversion_std==0).all())
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        for name in ['context','controlled_no_conversion','controlled_no_venue','controlled_no_goals']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(p).all() and (p>0).all());np.testing.assert_allclose(p.sum(1),1)
        for row in json.loads((out/'selection.json').read_text()):self.assertLess(row['validation_end'],row['season'][:4]+'-07-01')
