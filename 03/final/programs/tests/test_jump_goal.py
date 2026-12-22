import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from jump_goal_state import mixture_update,jump_history,JumpGoalState
from division_market_state import division_history


class JumpGoalTests(unittest.TestCase):
    def config(self):return dict(process=.05,market_noise=.08,xg_weight=.5,conversion_std=.15,venue_std=.15,goal_weight=.5)

    def fixtures(self):
        return pd.DataFrame(dict(league=['x']*5,season=['2018-2019','2019-2020','2019-2020','2019-2020','2019-2020'],
            date=pd.to_datetime(['2019-05-01','2019-08-01','2019-08-01','2019-08-02','2019-08-03']),
            home=['a','a','d','b','a'],away=['b','c','e','c','b'],division=[2,1,2,1,1],focal=[False,True,False,True,True],
            home_goals=[1]*5,away_goals=[0]*5,home_xg=[np.nan,1.5,np.nan,1.5,1.5],away_xg=[np.nan,.8,np.nan,.8,.8],
            market_log_home_rate=[np.log(1.5)]*5,market_log_away_rate=[np.log(1.2)]*5,inverse_valid=[True]*5,market_noise_multiplier=[1.]*5))

    def test_analytic_mixture_mean_covariance_and_evidence(self):
        mean=np.zeros(1);cov=np.ones((1,1));h=np.ones((1,1));r=np.ones(1);y=np.array([4.]);j=np.array([9.]);prior=.1
        m,c,info=mixture_update(mean,cov,h,y,r,j,prior)
        odds=prior/(1-prior)*np.sqrt(2/11)*np.exp(16/4-16/22);w=odds/(1+odds)
        expected=(1-w)*2+w*40/11;variance=(1-w)*.5+w*10/11+w*(1-w)*(40/11-2)**2
        np.testing.assert_allclose(m,[expected],atol=1e-12);np.testing.assert_allclose(c,[[variance]],atol=1e-12)
        self.assertAlmostEqual(info['posterior_jump_probability'],w)
        _,_,quiet=mixture_update(mean,cov,h,np.zeros(1),r,j,prior)
        self.assertLess(quiet['posterior_jump_probability'],prior)
        _,_,shock=mixture_update(mean,cov,h,np.array([20.]),r,j,prior)
        self.assertGreater(shock['posterior_jump_probability'],.999)

    def test_no_jump_exact_replay_and_disabled_states(self):
        data=self.fixtures();variant=dict(include_lower=True,division_gap=.6)
        old,_,_=division_history(data,self.config(),.6,True);new,_,trace=jump_history(data,self.config(),variant,0.,0.,'identity')
        columns=['state_A','state_D','state_H','home_rate','away_rate'];np.testing.assert_array_equal(old[columns],new[columns])
        self.assertEqual(len(trace),0)
        config=self.config();config['conversion_std']=0;config['venue_std']=0
        state=JumpGoalState(0.,.5,.1,'mixture',**config)
        for team in ['a','b']:state.register(team)
        state.advance(pd.Timestamp('2020-01-01'));state.update_day([('a','b',np.array([2.,-1.]),1,1.)],[],[])
        for start in state.teams.values():np.testing.assert_array_equal(np.diag(state.cov)[start+2:start+6],np.zeros(4))
        self.assertGreater(np.linalg.eigvalsh(state.cov).min(),-1e-8)

    def test_all_day_causality_in_both_families(self):
        data=self.fixtures();changed=data.copy();mask=changed.date>=pd.Timestamp('2019-08-01')
        changed.loc[mask,['market_log_home_rate','market_log_away_rate']]=[np.log(.4),np.log(3.)];changed.loc[mask,['home_goals','away_goals','home_xg','away_xg']]=[0,4,.2,3.]
        for family in ['mixture','diffuse']:
            before,a,trace=jump_history(data,self.config(),dict(include_lower=True,division_gap=.6),.25,.1,family)
            after,_,_=jump_history(changed,self.config(),dict(include_lower=True,division_gap=.6),.25,.1,family)
            pd.testing.assert_frame_equal(before[before.date==pd.Timestamp('2019-08-01')],after[after.date==pd.Timestamp('2019-08-01')])
            self.assertFalse(np.allclose(before.state_H.iloc[1:],after.state_H.iloc[1:]));self.assertLess(a[0]['max_map_residual'],1e-5)
            self.assertGreater(a[0]['covariance_min_eigenvalue'],-1e-8)
            if family=='mixture':self.assertTrue(trace.posterior_jump_probability.between(0,1).all())

    def test_saved_selection_and_numerics(self):
        out=ROOT/'results/jump_goal'
        if not (out/'run.json').exists():self.skipTest('Jump run incomplete')
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),111)
        for _,g in tuning.groupby('season'):
            self.assertEqual(g.selected.sum(),1);self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
        audit=pd.read_csv(out/'numerical_audit.csv');self.assertEqual(len(audit),108);self.assertLess(audit.max_map_residual.max(),1e-5);self.assertGreater(audit.covariance_min_eigenvalue.min(),-1e-8)
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        for name in ['jump','v12','diffuse_control']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy();self.assertTrue((p>0).all());np.testing.assert_allclose(p.sum(1),1)
        for choice in json.loads((out/'selection.json').read_text()):
            if choice['selection']['family']=='diffuse':
                g=pred[pred.season==choice['season']];np.testing.assert_array_equal(g[['jump_A','jump_D','jump_H']],g[['diffuse_control_A','diffuse_control_D','diffuse_control_H']])
