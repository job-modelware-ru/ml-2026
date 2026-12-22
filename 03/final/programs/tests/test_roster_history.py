import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from roster_history import build,FEATURES


class RosterHistoryTests(unittest.TestCase):
    def fixture(self):
        d=pd.DataFrame(dict(league=['x']*5,season=['2020-2021']*5,
            date=pd.date_range('2020-01-01',periods=5,freq='7D'),home=['A']*5,away=['B']*5,
            game_id=range(5),home_club_id=[1]*5,away_club_id=[2]*5,
            home_goals=[2]*5,away_goals=[0]*5,elo_diff=[0.]*5))
        starters={(g,c):list(range(1,12)) if c==1 else list(range(12,23)) for g in range(5) for c in [1,2]}
        appearances={g:[(p,90,1 if p==1 else 0) for p in range(1,23)] for g in range(5)}
        return d,starters,appearances

    def test_current_future_lineup_appearances_and_results_do_not_change_features(self):
        d,s,a=self.fixture();base=build(d,s,a)
        changed=d.copy();changed.loc[3:,'home_goals']=0;changed.loc[3:,'away_goals']=10
        s2=dict(s);a2=dict(a)
        for g in [3,4]:s2[g,1]=list(range(100,111));a2[g]=[(100,90,99)]
        other=build(changed,s2,a2)
        pd.testing.assert_frame_equal(base.iloc[:4],other.iloc[:4])
        self.assertTrue(base.iloc[3].home_past_roster_known)
        self.assertFalse(base.iloc[2].home_past_roster_known)

    def test_same_day_history_is_frozen(self):
        d,s,a=self.fixture();d.loc[1,'date']=d.loc[0,'date']
        p=build(d,s,a)
        np.testing.assert_array_equal(p.iloc[0][FEATURES],p.iloc[1][FEATURES])

    def test_saved_calendar_and_training_boundaries(self):
        out=ROOT/'results/roster_history'
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        q=p[['roster_A','roster_D','roster_H']].to_numpy()
        self.assertTrue(np.isfinite(q).all() and (q>0).all())
        np.testing.assert_allclose(q.sum(1),1)
        f=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(f.train_end)<pd.to_datetime(f.cutoff)).all())
