import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from availability_projection import examples,BASE,STATUS,fit_projection,projected,exposures_from_predictions


class AvailabilityProjectionTests(unittest.TestCase):
    def toy(self):
        fixtures=pd.DataFrame(dict(league=['x']*4,season=['2020-2021']*4,date=pd.to_datetime(['2020-08-01','2020-08-02','2020-08-02','2020-08-03']),
            home=['a','a','c','a'],away=['b','c','b','b'],game_id=[1,2,3,4],home_club_id=[1,1,3,1],away_club_id=[2,3,2,2]))
        starters={};minutes={};statuses={}
        for r in fixtures.itertuples():
            for c in [r.home_club_id,r.away_club_id]:
                squad=tuple(range(c*100,c*100+11));starters[(r.game_id,c)]=squad;minutes[(r.game_id,c)]={p:90. for p in squad};statuses[(r.game_id,c)]={p:'starting' for p in squad}
        return fixtures,starters,minutes,statuses

    def test_current_and_future_observations_do_not_change_features(self):
        f,s,m,e=self.toy();before=examples(f,s,m,e);s2=s.copy();m2=m.copy();e2=e.copy()
        for r in f[f.date>=pd.Timestamp('2020-08-02')].itertuples():
            for c in [r.home_club_id,r.away_club_id]:
                squad=tuple(range(c*1000,c*1000+11));s2[(r.game_id,c)]=squad;m2[(r.game_id,c)]={p:90. for p in squad};e2[(r.game_id,c)]={p:'starting' for p in squad}
        after=examples(f,s2,m2,e2);cols=['fixture_index','club_id','player_id']+BASE+STATUS
        pd.testing.assert_frame_equal(before[before.date==pd.Timestamp('2020-08-02')][cols].reset_index(drop=True),after[after.date==pd.Timestamp('2020-08-02')][cols].reset_index(drop=True))
        self.assertFalse(before[before.date==pd.Timestamp('2020-08-03')][cols].equals(after[after.date==pd.Timestamp('2020-08-03')][cols]))
        self.assertNotIn(99999,before.player_id.tolist())

    def test_absence_is_lagged_and_future_roster_is_not_added(self):
        f,s,m,e=self.toy();e[(1,1)][99999]='not_at_club';e[(1,1)][99998]='not_included';e[(1,1)][99997]='injured'
        data=examples(f,s,m,e);self.assertNotIn(99999,data.player_id.tolist());self.assertNotIn(99998,data.player_id.tolist())
        injured=data[(data.player_id==99997)&(data.fixture_index==1)].iloc[0]
        self.assertEqual(injured.status_injured,1);self.assertEqual(injured.days_since_status,1);self.assertEqual(injured.target,0)
        self.assertFalse((data.date==pd.Timestamp('2020-08-01')).any())

    def test_observed_transfer_removes_previous_club_candidate(self):
        f,s,m,e=self.toy();s[(2,3)]=tuple([100]+list(range(301,311)));m[(2,3)]={p:90. for p in s[(2,3)]};e[(2,3)]={p:'starting' for p in s[(2,3)]}
        e[(2,1)][100]='not_at_club';m[(2,1)][100]=0
        data=examples(f,s,m,e);self.assertFalse(((data.fixture_index==3)&(data.club_id==1)&(data.player_id==100)).any())

    def test_projection_cutoff_fallback_and_exposure_normalization(self):
        f,s,m,e=self.toy();data=examples(f,s,m,e)
        train=data[data.date<pd.Timestamp('2020-08-03')];model,info=fit_projection(train,'2020-08-03',True);self.assertIsNone(model);self.assertTrue(info['fallback'])
        with self.assertRaises(ValueError):fit_projection(data,'2020-08-03',False)
        p=projected(model,data);ex=exposures_from_predictions(data,p,len(f));self.assertEqual(ex[0],({},{}))
        for pair in ex[1:]:
            for own in pair:
                if own:self.assertAlmostEqual(sum(own.values()),1.)

    def test_saved_source_selection_and_fit_boundaries(self):
        out=ROOT/'results/availability_projection'
        if not (out/'run.json').exists():self.skipTest('Full run incomplete')
        manifest=json.loads((ROOT/'data/availability_manifest.json').read_text());self.assertEqual(manifest['n_sources'],348);self.assertFalse(manifest['status_details_used'])
        audit=pd.read_csv(ROOT/'data/availability_audit.csv');self.assertEqual(len(audit),12792)
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),21)
        for _,g in tuning.groupby('season'):
            self.assertEqual(g.selected.sum(),1);self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
        for name in ['fits','projection_fits']:
            fits=pd.read_csv(out/f'{name}.csv');self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        for name in ['projection','v10','no_availability']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy();self.assertTrue((p>0).all());np.testing.assert_allclose(p.sum(1),1)
        run=json.loads((out/'run.json').read_text());self.assertFalse(run['current_status_used']);self.assertFalse(run['current_XI_or_minutes_used'])
