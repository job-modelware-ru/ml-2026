import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from league_adaptation import LeagueFeatures,COLUMNS


class LeagueAdaptationTests(unittest.TestCase):
    def data(self):
        data=pd.DataFrame({c:[1.,2.,3.,4.] for c in COLUMNS})
        data['league']=['a','a','b','b']
        return data

    def test_zero_scale_is_exact_standardization(self):
        from sklearn.preprocessing import StandardScaler
        x=self.data();transform=LeagueFeatures(0).fit(x)
        np.testing.assert_array_equal(transform.transform(x),StandardScaler().fit_transform(x[COLUMNS]))

    def test_interactions_are_masked_and_not_rescaled(self):
        x=self.data();m=LeagueFeatures(.25,False).fit(x)
        values=m.transform(x);n=len(COLUMNS)
        np.testing.assert_array_equal(values[2:,n:2*n],0)
        np.testing.assert_array_equal(values[:2,2*n:3*n],0)
        np.testing.assert_allclose(values[:2,n:2*n],values[:2,:n]*.25)

    def test_prediction_data_cannot_refit_scaler(self):
        x=self.data();m=LeagueFeatures(.5).fit(x)
        mean=m.scaler_.mean_.copy()
        changed=x.copy();changed[COLUMNS]=1000.
        m.transform(changed)
        np.testing.assert_array_equal(mean,m.scaler_.mean_)

    def test_saved_forecasts_and_pooled_control(self):
        out=ROOT/'results/league_adaptation'
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in ['pooled','partial','separate']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all())
            np.testing.assert_allclose(q.sum(1),1)
        np.testing.assert_allclose(p[['pooled_A','pooled_D','pooled_H']],p[['monthly_A','monthly_D','monthly_H']],atol=1e-8)
        fits=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        tuning=pd.read_csv(out/'tuning.csv')
        for _,g in tuning.groupby('season'):
            best=g.sort_values(['validation_log_loss','scale']).iloc[0].scale
            self.assertEqual(g[g.selected].scale.tolist(),[best])
