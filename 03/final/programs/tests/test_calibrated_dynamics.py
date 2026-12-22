import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from calibrated_dynamics import CalibratedState,scale_curve,history
from division_market_state import division_history


class CalibratedDynamicsTests(unittest.TestCase):
    def config(self):return dict(process=.05,market_noise=.08,xg_weight=.5,conversion_std=.15,venue_std=.15,goal_weight=.5)
    def data(self):
        return pd.DataFrame(dict(league=['x']*3,season=['2019-2020']*3,date=pd.to_datetime(['2020-01-01','2020-01-02','2020-02-01']),
            home=['a','b','a'],away=['b','a','b'],division=[1]*3,focal=[True]*3,home_goals=[1]*3,away_goals=[0]*3,
            home_xg=[1.5]*3,away_xg=[.8]*3,market_log_home_rate=[np.log(1.5)]*3,market_log_away_rate=[np.log(1.2)]*3,
            inverse_valid=[True]*3,market_noise_multiplier=[1.]*3))

    def test_scalar_mle_uses_only_past_and_fixed_minimum(self):
        records=pd.DataFrame(dict(league=['x']*3,date=['2020-01-01','2020-01-02','2020-02-02'],n_observations=[50,50,100],normalized_innovation=[.04,.16,999.]))
        calendar=pd.DataFrame(dict(league=['x']*3,date=pd.to_datetime(['2020-01-01','2020-02-01','2020-03-01'])))
        curve=scale_curve(records,calendar);self.assertEqual(curve.scale.iloc[0],1.);self.assertTrue(curve.fallback.iloc[0])
        self.assertAlmostEqual(curve.scale.iloc[1],np.sqrt(.1));self.assertEqual(curve.scale.iloc[2],2.)
        records.loc[2,'normalized_innovation']=1e-12;changed=scale_curve(records,calendar);self.assertEqual(curve.scale.iloc[1],changed.scale.iloc[1])
        records.loc[:,'normalized_innovation']=0;zero=scale_curve(records,calendar);self.assertEqual(zero.scale.iloc[1],.05)

    def test_observer_and_unit_scale_preserve_exact_state(self):
        data=self.data();variant=dict(include_lower=False,division_gap=0.)
        old,_,_=division_history(data,self.config(),0.,False)
        observer,_,records=history(data,self.config(),variant,'observer')
        schedule=pd.DataFrame(dict(league=['x','x'],month=['2020-01','2020-02'],scale=[1.,1.]))
        replay,_,_=history(data,self.config(),variant,'calibrated',schedule)
        for new in [observer,replay]:np.testing.assert_array_equal(old[['state_A','state_D','state_H']],new[['state_A','state_D','state_H']])
        self.assertTrue((records.n_observations==2).all());self.assertTrue((records.normalized_innovation>=0).all())

    def test_common_covariance_scale_preserves_price_only_means(self):
        data=self.data();config=self.config();config['xg_weight']=0.;config['goal_weight']=0.
        variant=dict(include_lower=False,division_gap=0.)
        original,_,_=division_history(data,config,0.,False)
        schedule=pd.DataFrame(dict(league=['x','x'],month=['2020-01','2020-02'],scale=[.1,.3]))
        scaled,_,_=history(data,config,variant,'calibrated',schedule)
        np.testing.assert_allclose(original[['state_A','state_D','state_H']],scaled[['state_A','state_D','state_H']],atol=1e-12,rtol=0)

    def test_new_team_covariance_scales_without_changing_mean(self):
        c=self.config();state=CalibratedState(.6,{'2020-01':.5,'2020-02':.25},0.,0.,'gaussian',**c)
        state.register('a',2);state.advance(pd.Timestamp('2020-01-01'));start=state.teams['a']
        self.assertAlmostEqual(state.mean[start],-.3);self.assertAlmostEqual(state.cov[start,start],.35**2*.5**2)
        state.register('b',1);start=state.teams['b'];self.assertAlmostEqual(state.cov[start,start],.35**2*.5**2)
        state.advance(pd.Timestamp('2020-02-01'));self.assertAlmostEqual(state.process,c['process']*.25);self.assertAlmostEqual(state.market_noise,c['market_noise']*.25)
        self.assertGreater(np.linalg.eigvalsh(state.cov).min(),-1e-8)

    def test_future_perturbation_under_calibrated_mixture(self):
        data=self.data();changed=data.copy();mask=changed.date>=pd.Timestamp('2020-01-02')
        changed.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals']]=[1.,-1.,4.,.2,4,0]
        schedule=pd.DataFrame(dict(league=['x','x'],month=['2020-01','2020-02'],scale=[.2,.3]));variant=dict(include_lower=False,division_gap=0.)
        before,a,_=history(data,self.config(),variant,'calibrated',schedule,.25,.1,'mixture');after,_,_=history(changed,self.config(),variant,'calibrated',schedule,.25,.1,'mixture')
        pd.testing.assert_frame_equal(before.iloc[:2],after.iloc[:2]);self.assertFalse(np.allclose(before.state_H.iloc[2:],after.state_H.iloc[2:]));self.assertGreater(a[0]['covariance_min_eigenvalue'],-1e-8)

    def test_saved_curves_selection_and_replay(self):
        out=ROOT/'results/calibrated_dynamics'
        if not (out/'run.json').exists():self.skipTest('Calibrated dynamics run incomplete')
        c=pd.read_csv(out/'scale_curve.csv');self.assertTrue(c.scale.between(.05,2).all());self.assertTrue((c.loc[c.fallback,'scale']==1.).all())
        valid=c.train_end.notna();self.assertTrue((pd.to_datetime(c.loc[valid,'train_end'])<pd.to_datetime(c.loc[valid,'cutoff'])).all())
        refs=pd.read_csv(out/'reference_replay.csv');self.assertEqual(len(refs),3);self.assertTrue((refs.n_matches==6396).all());self.assertLess(refs.max_probability_error.max(),1e-10)
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),66)
        for _,g in tuning.groupby('season'):
            self.assertEqual(g.selected.sum(),1);self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
        audit=pd.read_csv(out/'numerical_audit.csv');self.assertEqual(len(audit),63);self.assertGreater(audit.covariance_min_eigenvalue.min(),-1e-8);self.assertLess(audit.max_map_residual.max(),1e-5)
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in ['calibrated','v12','gaussian_control','uncalibrated_control']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy();self.assertTrue((q>0).all());np.testing.assert_allclose(q.sum(1),1)

        for setting in json.loads((out/'selection.json').read_text()):
            if setting['selection']['family'] in ['gaussian','v12_identity']:
                g=p[p.season==setting['season']]
                np.testing.assert_array_equal(g[['uncalibrated_control_A','uncalibrated_control_D','uncalibrated_control_H']],g[['v12_A','v12_D','v12_H']])


class ComponentAuditTests(unittest.TestCase):
    def test_unused_component_audit_preserves_primary_guard(self):
        from aligned_exposure_forecast import component_audit
        audit = component_audit([2e-8], [0.], False)
        self.assertFalse(audit['component_matches_saved'])
        self.assertEqual(audit['component_max_absolute_difference'], 2e-8)
        with self.assertRaises(AssertionError):
            component_audit([2e-8], [0.], True)
        self.assertTrue(component_audit([1e-10], [0.], True)['component_matches_saved'])
