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
    from division_market_state import DivisionState,division_history,transition_flags
    from context_goal_state import context_history
    from joint_goal_experiment import load_data
    from import_division_market import normalize
    from import_lineups import KEYS


@unittest.skipUnless(AVAILABLE,'Install requirements-catboost.txt')
class DivisionBridgeTests(unittest.TestCase):
    def config(self):
        return dict(process=.1,market_noise=.08,xg_weight=2.,conversion_std=.15,venue_std=.15,goal_weight=.5)

    def test_division_prior_pace_and_continuity(self):
        state=DivisionState(1.2,**self.config())
        for team,d in [('a',2),('b',2),('top',1)]:state.register(team,d,pd.Timestamp('2018-08-01'))
        baseline=DivisionState(0.,**self.config())
        for team,d in [('a',2),('b',2),('top',1)]:baseline.register(team,d,pd.Timestamp('2018-08-01'))
        np.testing.assert_allclose(state.predict('a','b',2)[0],baseline.predict('a','b',2)[0])
        self.assertLess(state.predict('a','top',1)[0][2],baseline.predict('a','top',1)[0][2])
        before=state.mean.copy();state.register('a',1,pd.Timestamp('2019-08-01'))
        np.testing.assert_array_equal(state.mean,before)
        self.assertEqual(len(state.transitions),1)
        top_before=state.predict('a','b',1)[0];state.mean[4]=.4
        np.testing.assert_array_equal(state.predict('a','b',1)[0],top_before)
        self.assertFalse(np.allclose(state.predict('a','b',2)[0],top_before))

    def fixtures(self):
        return pd.DataFrame(dict(league=['x']*5,season=['2018-2019','2019-2020','2019-2020','2019-2020','2019-2020'],
            date=pd.to_datetime(['2019-05-01','2019-08-01','2019-08-01','2019-08-02','2019-08-03']),
            home=['a','a','d','b','a'],away=['b','c','e','c','b'],division=[2,1,2,1,1],focal=[False,True,False,True,True],
            home_goals=[1]*5,away_goals=[0]*5,home_xg=[np.nan,1.5,np.nan,1.5,1.5],away_xg=[np.nan,.8,np.nan,.8,.8],
            market_log_home_rate=[np.log(1.5)]*5,market_log_away_rate=[np.log(1.2)]*5,inverse_valid=[True]*5,market_noise_multiplier=[1.]*5))

    def test_short_top_replay_and_whole_day_causality(self):
        data=self.fixtures();top=data[data.focal].copy()
        before,_,_=division_history(top,self.config(),include_lower=False)
        expected,_=context_history(top,**self.config())
        np.testing.assert_allclose(before[['state_A','state_D','state_H']],expected[['state_A','state_D','state_H']],atol=1e-12)
        baseline,_,_=division_history(data,self.config(),division_gap=.6)
        changed=data.copy();mask=changed.date>=pd.Timestamp('2019-08-01')
        changed.loc[mask,['home_goals','away_goals','home_xg','away_xg']]=[5,0,4.,.1]
        changed.loc[mask,['market_log_home_rate','market_log_away_rate']]=[np.log(.3),np.log(3.)]
        altered,_,_=division_history(changed,self.config(),division_gap=.6)
        pd.testing.assert_frame_equal(baseline.iloc[:1],altered.iloc[:1])
        self.assertFalse(np.allclose(baseline.iloc[1:].state_H,altered.iloc[1:].state_H))
        pd.testing.assert_frame_equal(transition_flags(data),transition_flags(changed))

    def test_administrative_score_is_not_treated_as_played(self):
        teams=['Bolton','Brentford']+[f'Team{i}' for i in range(22)]
        rows=[dict(Date='10/08/2018',HomeTeam=h,AwayTeam=a,FTHG=1,FTAG=0,FTR='H',B365A=3.5,B365D=3.,B365H=2.2)
              for h in teams for a in teams if h!=a]
        raw=pd.DataFrame(rows)
        mask=raw.HomeTeam.eq('Bolton')&raw.AwayTeam.eq('Brentford')
        raw.loc[mask,['Date','FTHG','FTAG','FTR']]=['27/04/2019',0,1,'A']
        frame,audit,exclusions=normalize(raw,'epl','2018-2019',2,'E1')
        self.assertEqual(len(frame),551);self.assertEqual(audit['n_missing_fixtures'],1)
        self.assertEqual(exclusions[0]['reason'],'verified_administrative_not_played')

    def test_frozen_focal_history_and_source_audit(self):
        data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);old=load_data()
        focal=data[data.focal].merge(old,on=KEYS,validate='one_to_one',suffixes=('_new','_old'))
        self.assertEqual(len(data),35768);self.assertEqual(len(focal),6396)
        for c in ['home_goals','away_goals','home_xg','away_xg','market_log_home_rate','market_log_away_rate']:
            np.testing.assert_allclose(focal[c+'_new'],focal[c+'_old'],atol=2e-15,rtol=0,equal_nan=True)
        manifest=json.loads((ROOT/'data/division_market_manifest.json').read_text())
        self.assertEqual(manifest['n_sources'],72);self.assertEqual(manifest['n_administrative_excluded'],22)
        self.assertEqual(manifest['n_missing_prices'],8);self.assertLess(manifest['max_inverse_error'],1e-6)
        self.assertTrue(data.loc[data.division==2,['home_xg','away_xg']].isna().all().all())

    def test_saved_past_selection_and_gated_invariance(self):
        out=ROOT/'results/division_bridge'
        if not (out/'metrics.csv').exists():self.skipTest('Full run not complete')
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),243)
        for _,g in tuning.groupby('season'):
            self.assertEqual(int(g.selected.sum()),1);self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
        audit=pd.read_csv(out/'numerical_audit.csv');self.assertEqual(len(audit),36)
        self.assertGreater(audit.covariance_min_eigenvalue.min(),-1e-8);self.assertLess(audit.max_map_residual.max(),1e-5)
        for s in json.loads((out/'selection.json').read_text()):
            self.assertLess(s['validation_end'],s['season'][:4]+'-07-01')
            g=pred[pred.season==s['season']]
            if s['selection']['policy']=='transition':
                g=g[~g.transfer_gate]
                np.testing.assert_array_equal(g[['bridge_A','bridge_D','bridge_H']].to_numpy(),g[['v8_A','v8_D','v8_H']].to_numpy())
        p=pred[['bridge_A','bridge_D','bridge_H']].to_numpy();self.assertTrue(np.isfinite(p).all() and (p>0).all());np.testing.assert_allclose(p.sum(1),1)
