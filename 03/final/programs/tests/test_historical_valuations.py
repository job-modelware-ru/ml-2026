import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from historical_valuations import lookup,build
import tests.test_roster_history as roster_tests


class HistoricalValuationTests(unittest.TestCase):
    def test_strict_cutoff_does_not_include_same_day_or_future(self):
        dates=np.array(['2020-01-01','2020-02-01','2020-03-01'],dtype='datetime64[ns]')
        history={1:(dates,np.array([1.,2.,99.]))}
        self.assertEqual(lookup(history,1,pd.Timestamp('2020-02-01'))[0],1.)
        self.assertIsNone(lookup(history,1,pd.Timestamp('2020-01-01')))
        self.assertIsNone(lookup(history,99,pd.Timestamp('2020-02-01')))

    def test_future_valuations_and_current_xi_do_not_change_features(self):
        d,s,_=roster_tests.RosterHistoryTests().fixture()
        v=pd.DataFrame(dict(player_id=list(range(1,23)),date=pd.to_datetime(['2019-01-01']*22),market_value_in_eur=[1e6]*22))
        base=build(d,s,v,30)
        changed=pd.concat([v,pd.DataFrame(dict(player_id=[1],date=pd.to_datetime(['2021-01-01']),market_value_in_eur=[1e9]))])
        s2=dict(s);s2[3,1]=list(range(100,111))
        other=build(d,s2,changed,30)
        pd.testing.assert_frame_equal(base.iloc[:4],other.iloc[:4])

    def test_saved_calendar_probability_and_selection(self):
        out=ROOT/'results/historical_valuations'
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in ['valuation_selected','valuation_fixed','lag90_fixed']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all())
            np.testing.assert_allclose(q.sum(1),1)
        f=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(f.train_end)<pd.to_datetime(f.cutoff)).all())
        for _,g in pd.read_csv(out/'tuning.csv').groupby(['season','parameter']):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
