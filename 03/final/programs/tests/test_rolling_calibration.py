import importlib.util
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import check_grad

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
AVAILABLE=importlib.util.find_spec('catboost') is not None
if AVAILABLE:
    from rolling_outcome_calibration import structured_objective,temperature_objective,predict,rolling
    from market_closing_history import CLOSING


@unittest.skipUnless(AVAILABLE,'Install requirements-catboost.txt')
class RollingCalibrationTests(unittest.TestCase):
    def test_gradients_and_identity(self):
        rng=np.random.default_rng(42);p=rng.dirichlet([2,3,4],size=30);target=rng.dirichlet([2,3,4],size=30)
        for fun,theta in [(structured_objective,np.array([1.1,.1,-.1])),(temperature_objective,np.array([.1]))]:
            error=check_grad(lambda x:fun(x,p,target,.1)[0],lambda x:fun(x,p,target,.1)[1],theta)
            self.assertLess(error,1e-6)
        for model in [dict(family='identity'),dict(family='temperature',parameters=[0.]),dict(family='structured',parameters=[1.,0.,0.])]:
            np.testing.assert_allclose(predict(model,p),p,atol=1e-14)

    def test_rolling_head_ignores_current_month_and_future_labels(self):
        rng=np.random.default_rng(42);n=122
        frame=pd.DataFrame(dict(date=pd.date_range('2021-06-01',periods=n),target=(['A','D','H']*41)[:n]))
        frame['season']=np.where(frame.date<pd.Timestamp('2021-08-01'),'2020-2021','2021-2022')
        frame[['raw_A','raw_D','raw_H']]=rng.dirichlet([2,3,4],size=n);frame[CLOSING]=rng.dirichlet([2,3,4],size=n)
        config=dict(family='structured',market_weight=.5,penalty=.1)
        logs=[];before=rolling(frame,'2021-2022',config,logs,'test')
        changed=frame.copy();mask=changed.date>=pd.Timestamp('2021-08-01');changed.loc[mask,'target']='H';changed.loc[mask,CLOSING]=[.1,.1,.8]
        after=rolling(changed,'2021-2022',config,[],'test')
        np.testing.assert_array_equal(before[:31],after[:31])
        self.assertFalse(np.allclose(before[31:],after[31:]))
        self.assertTrue(all(row['train_end']<row['cutoff'] for row in logs))

    def test_saved_past_selection_and_dates(self):
        out=ROOT/'results/rolling_calibration'
        pred=pd.read_csv(out/'predictions.csv');self.assertEqual(len(pred),3198)
        p=pred[['calibrated_A','calibrated_D','calibrated_H']].to_numpy();np.testing.assert_allclose(p.sum(1),1)
        self.assertTrue(np.isfinite(p).all() and (p>0).all())
        fits=pd.read_csv(out/'fits.csv');self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        early=pd.read_csv(out/'backbone_2020_fits.csv');self.assertTrue((pd.to_datetime(early.train_end)<pd.to_datetime(early.cutoff)).all())
        self.assertEqual(early.n_test.sum(),1066)
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),69)
        for _,g in tuning.groupby('season'):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
