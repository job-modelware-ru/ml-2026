import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from monthly_adaptation import training_before


class MonthlyAdaptationTests(unittest.TestCase):
    def test_cutoff_excludes_same_day_and_future(self):
        data=pd.DataFrame({'date':pd.to_datetime(['2020-07-01','2023-01-31','2023-02-01','2023-02-02']),
                           'season':['2019-2020','2022-2023','2022-2023','2022-2023'], 'target':['H','A','D','H']})
        cutoff=pd.Timestamp('2023-02-01')
        before=training_before(data,cutoff)
        self.assertEqual(before.index.tolist(),[1])
        changed=data.copy()
        changed.loc[changed.date>=cutoff,'target']='A'
        pd.testing.assert_frame_equal(before,training_before(changed,cutoff))

    def test_saved_refits_and_probability_coverage(self):
        fits=pd.read_csv(ROOT/'results/monthly_adaptation/fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        p=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv')
        self.assertEqual(len(p),3198)
        values=p[['monthly_A','monthly_D','monthly_H']].to_numpy()
        self.assertTrue(np.isfinite(values).all() and (values>0).all())
        np.testing.assert_allclose(values.sum(1),1)

    def test_first_month_reproduces_frozen_control(self):
        p=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
        months=p.date.dt.to_period('M')
        first=months.groupby(p.season).transform('min')
        mask=months==first
        np.testing.assert_allclose(p.loc[mask,['monthly_A','monthly_D','monthly_H']],
                                   p.loc[mask,['dynamic_A','dynamic_D','dynamic_H']],atol=1e-8)
