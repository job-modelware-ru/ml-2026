import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from wide_calendar import build,WIDE
import tests.test_roster_history as roster_tests


class WideCalendarTests(unittest.TestCase):
    def test_current_and_future_outcomes_cannot_change_current_ratings(self):
        data,_,_=roster_tests.RosterHistoryTests().fixture()
        games=data.rename(columns={'home_goals':'home_club_goals','away_goals':'away_club_goals'}).assign(competition_id='X')
        base=build(data,games,40,80)
        changed=games.copy();changed.loc[2:,'home_club_goals']=0;changed.loc[2:,'away_club_goals']=20
        other=build(data,changed,40,80)
        pd.testing.assert_frame_equal(base.iloc[:3],other.iloc[:3])
        self.assertEqual(base.iloc[0].wide_elo_diff,0)
        self.assertGreater(base.iloc[1].wide_elo_diff,0)

    def test_same_day_uses_frozen_state(self):
        data,_,_=roster_tests.RosterHistoryTests().fixture()
        data.loc[1,'date']=data.loc[0,'date']
        games=data.rename(columns={'home_goals':'home_club_goals','away_goals':'away_club_goals'}).assign(competition_id='X')
        f=build(data,games,40,80)
        np.testing.assert_array_equal(f.iloc[0][WIDE],f.iloc[1][WIDE])

    def test_saved_coverage_and_past_only_model_fits(self):
        out=ROOT/'results/wide_calendar';p=pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(p),3198)
        q=p[['wide_A','wide_D','wide_H']].to_numpy()
        self.assertTrue(np.isfinite(q).all() and (q>0).all())
        np.testing.assert_allclose(q.sum(1),1)
        f=pd.read_csv(out/'fits.csv');self.assertTrue((pd.to_datetime(f.train_end)<pd.to_datetime(f.cutoff)).all())
        for _,g in pd.read_csv(out/'tuning.csv').groupby('season'):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
