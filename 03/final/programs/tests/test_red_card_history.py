import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from red_card_history import clean_features
from dynamic_xg_experiment import build_ratings,RATINGS
from import_lineups import KEYS


class RedCardHistoryTests(unittest.TestCase):
    def fixture(self):
        raw=pd.DataFrame(dict(league=['x']*4,season=['2020-2021']*4,
            date=pd.date_range('2020-08-01',periods=4,freq='7D'),home=['A']*4,away=['B']*4,
            home_goals=[2]*4,away_goals=[1]*4,home_xg=[2.,5.,1.,2.],away_xg=[1.,.1,1.,1.]))
        audit=raw[KEYS].copy();audit['xg_update_allowed']=[True,False,True,True]
        return raw,audit

    def test_current_and_future_card_filters_do_not_change_current_features(self):
        raw,audit=self.fixture();base=clean_features(raw,audit)
        changed=audit.copy();changed.loc[1:,'xg_update_allowed']=~changed.loc[1:,'xg_update_allowed']
        other=clean_features(raw,changed)
        cols=['xg_for_diff','xg_against_diff','xg_history_min']
        pd.testing.assert_frame_equal(base.iloc[:2][cols],other.iloc[:2][cols])
        np.testing.assert_allclose(build_ratings(base,.05).iloc[:2][RATINGS],build_ratings(other,.05).iloc[:2][RATINGS])

    def test_filtered_history_keeps_goals_and_all_matches(self):
        raw,audit=self.fixture();clean=clean_features(raw,audit)
        self.assertEqual(len(clean),len(raw))
        self.assertTrue(clean.home_goals.equals(raw.home_goals))
        self.assertEqual(clean.iloc[2].xg_history_min,1)
        self.assertEqual(clean.iloc[2].xg_for_diff,1.)

    def test_saved_replay_and_temporal_boundaries(self):
        out=ROOT/'results/red_card_history';p=pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(p),3198)
        np.testing.assert_allclose(p[['replay_v35_A','replay_v35_D','replay_v35_H']],p[['wide_A','wide_D','wide_H']],atol=1e-8)
        for name in ['clean_both','clean_ratings']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all());np.testing.assert_allclose(q.sum(1),1)
        f=pd.read_csv(out/'fits.csv');self.assertTrue((pd.to_datetime(f.train_end)<pd.to_datetime(f.cutoff)).all())
        a=pd.read_csv(out/'card_audit.csv')
        self.assertFalse(a.loc[~a.card_observed,'xg_update_allowed'].any())
