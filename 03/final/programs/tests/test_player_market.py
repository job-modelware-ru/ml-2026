import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from player_market import exposure,roster_exposures,design_row,fit,predict,correct


class PlayerMarketTests(unittest.TestCase):
    def toy(self):
        frame=pd.DataFrame(dict(league=['x']*4,season=['2020-2021']*4,date=pd.to_datetime(['2020-08-01','2020-08-02','2020-08-02','2020-08-03']),
            home=['a','a','c','a'],away=['b','c','b','b'],game_id=[1,2,3,4],home_club_id=[1,1,3,1],away_club_id=[2,3,2,2]))
        starters={}
        for r in frame.itertuples():
            for c in [r.home_club_id,r.away_club_id]:starters[(r.game_id,c)]=tuple(range(c*100,c*100+11))
        return frame,starters

    def test_past_rosters_exclude_whole_current_day_and_future(self):
        frame,starters=self.toy();before,cov=roster_exposures(frame,starters)
        changed=starters.copy()
        for r in frame[frame.date>=pd.Timestamp('2020-08-02')].itertuples():
            for c in [r.home_club_id,r.away_club_id]:changed[(r.game_id,c)]=tuple(range(c*1000,c*1000+11))
        after,_=roster_exposures(frame,changed)
        for name in ['last','mean5']:
            self.assertEqual(before[name][:3],after[name][:3]);self.assertNotEqual(before[name][3],after[name][3])
        self.assertEqual(before['last'][0],({},{}))
        for side in ['home','away']:
            dates=pd.to_datetime(cov[f'{side}_last_source_date']);self.assertTrue((dates.isna()|(dates<cov.date)).all())
        for own,opponent in before['mean5']:
            for values in [own,opponent]:self.assertAlmostEqual(sum(values.values()),float(bool(values)))

    def test_player_identity_transfers_and_partner_opponent_features(self):
        own=exposure(range(11));opp=exposure(range(11,22))
        a=design_row('x',1,2,own,opp,True);b=design_row('x',3,4,own,opp,False)
        self.assertEqual(a['player_attack:0'],b['player_attack:0']);self.assertIn('player_vulnerability:11',a)
        self.assertNotIn('player_attack:11',a);self.assertNotIn('club_attack:1',b)
        c=design_row('x',1,2,{},opp,True,False)
        self.assertEqual(c['missing_own'],1.);self.assertFalse(any(k.startswith('player_') for k in c))

    def test_regularized_fit_unknown_players_and_strict_cutoff(self):
        dates=pd.date_range('2020-01-01',periods=12)
        rows=[design_row('x',1 if i%2 else 2,2 if i%2 else 1,exposure(range(11)),exposure(range(11,22)),bool(i%2)) for i in range(12)]
        target=np.linspace(-.3,.3,12);model,audit=fit(rows,target,dates,'2020-02-01',1.,365)
        self.assertLess(audit['normal_equation_residual'],1e-5)
        pred=predict(model,[rows[0],design_row('x',3,4,exposure(range(100,111)),{},False)])
        self.assertEqual(pred.shape,(1,2));self.assertTrue(np.isfinite(pred).all())
        with self.assertRaises(ValueError):fit(rows,target,dates,'2020-01-12',1.,365)

    def test_correction_identity_clipping_and_probability_simplex(self):
        baseline=np.array([[.2,.3,.5],[.6,.25,.15]]);rates=np.log([[1.5,1.],[.8,2.]])
        np.testing.assert_array_equal(correct(baseline,rates,np.ones((2,2)),0),baseline)
        np.testing.assert_allclose(correct(baseline,rates,np.zeros((2,2)),1),baseline,atol=1e-15)
        p=correct(baseline,rates,np.array([[50.,-50.],[-50.,50.]]),1)
        expected=correct(baseline,rates,np.array([[.7,-.7],[-.7,.7]]),1)
        np.testing.assert_allclose(p,expected);np.testing.assert_allclose(p.sum(1),1);self.assertTrue((p>0).all())

    def test_saved_selection_coverage_and_time_boundaries(self):
        out=ROOT/'results/player_market'
        if not (out/'run.json').exists():self.skipTest('Run not complete')
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),111)
        for _,g in tuning.groupby('season'):
            self.assertEqual(g.selected.sum(),1);self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
        fits=pd.read_csv(out/'fits.csv');self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        self.assertLess(fits.normal_equation_residual.max(),1e-5)
        coverage=pd.read_csv(out/'coverage.csv');self.assertEqual(len(coverage),6396)
        for side in ['home','away']:
            dates=pd.to_datetime(coverage[f'{side}_last_source_date']);self.assertTrue((dates.isna()|(dates<pd.to_datetime(coverage.date))).all())
        for name in ['player','v9','no_player']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy();self.assertTrue((p>0).all());np.testing.assert_allclose(p.sum(1),1)
        run=json.loads((out/'run.json').read_text());self.assertFalse(run['current_XI_used']);self.assertFalse(run['current_prices_used'])
