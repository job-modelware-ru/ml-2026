import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from multihorizon_experiment import build_form,SHORT,RELIABILITY,GROUPS


class MultihorizonTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame(dict(league=['x']*3,season=['2022-2023']*3,
            date=pd.to_datetime(['2022-08-01','2022-08-08','2022-08-15']),
            home=['A']*3,away=['B']*3,home_xg=[2.,1.,3.],away_xg=[1.,2.,1.],
            home_expected_xg=[1.]*3,away_expected_xg=[1.]*3))

    def test_current_and_future_xg_cannot_change_current_features(self):
        data=self.fixture();base=build_form(data,.25)
        changed=data.copy();changed.loc[1:,['home_xg','away_xg']]=99.
        other=build_form(changed,.25)
        pd.testing.assert_frame_equal(base.iloc[:2],other.iloc[:2])
        self.assertAlmostEqual(base.iloc[1].home_short_attack,.25)
        self.assertAlmostEqual(base.iloc[1].home_log_history,np.log(2))

    def test_missing_xg_does_not_update_either_side(self):
        data=self.fixture();data.loc[0,'home_xg']=np.nan
        f=build_form(data,.25)
        self.assertEqual(f.iloc[1].home_short_attack,0)
        self.assertEqual(f.iloc[1].away_log_history,0)

    def test_leagues_and_same_day_batches_are_isolated(self):
        data=self.fixture()
        other=data.copy();other['league']='y';other['home_xg']=100.
        full=build_form(pd.concat([data,other]),.25)
        pd.testing.assert_frame_equal(build_form(data,.25),full[full.league=='x'].reset_index(drop=True))
        data.loc[1,'date']=data.loc[0,'date']
        f=build_form(data,.25)
        np.testing.assert_array_equal(f.iloc[0][SHORT+RELIABILITY],f.iloc[1][SHORT+RELIABILITY])

    def test_saved_coverage_and_frozen_temporal_selection(self):
        out=ROOT/'results/multihorizon'
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in GROUPS:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all())
            np.testing.assert_allclose(q.sum(1),1)
        fits=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        tuning=pd.read_csv(out/'tuning.csv')
        for _,g in tuning.groupby(['season','model']):
            best=g.sort_values(['validation_log_loss','beta']).iloc[0].beta
            self.assertEqual(g[g.selected].beta.tolist(),[best])
        self.assertFalse(any('market' in c or 'odds' in c for cols in GROUPS.values() for c in cols))
