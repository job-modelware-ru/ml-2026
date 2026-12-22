import importlib.util
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
AVAILABLE=importlib.util.find_spec('catboost') is not None
if AVAILABLE:
    from categorical_boosting import NUMERIC,model,pool,predict,choose_mixture


@unittest.skipUnless(AVAILABLE,'Install requirements-catboost.txt for this experiment')
class CategoricalBoostingTests(unittest.TestCase):
    def test_predictions_ignore_test_outcomes_and_classes_align(self):
        n=90
        frame=pd.DataFrame({c:np.linspace(0,1,n) for c in NUMERIC})
        frame['league']='x';frame['home']=['A','B','C']*30;frame['away']=['B','C','A']*30
        frame['target']=['A','D','H']*30;frame['date']=pd.date_range('2020-01-01',periods=n)
        m=model({'depth':3,'l2_leaf_reg':30},5)
        m.fit(pool(frame.iloc[:75],None,True),use_best_model=False)
        p=predict(m,frame.iloc[75:])
        changed=frame.iloc[75:].copy();changed['target']='H'
        np.testing.assert_array_equal(p,predict(m,changed))
        np.testing.assert_allclose(p.sum(1),1)

    def test_validation_mixture_can_reject_bad_component(self):
        good=np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])
        bad=np.ones((3,3))/3
        best,rows=choose_mixture(good,bad,np.arange(3))
        self.assertEqual(best['boost_weight'],1.)
        self.assertEqual(sum(r['selected'] for r in rows),1)

    def test_saved_past_only_stopping_and_replay(self):
        out=ROOT/'results/categorical_boosting'
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in ['hybrid','boost']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all());np.testing.assert_allclose(q.sum(1),1)
        np.testing.assert_allclose(p[['replay_v35_A','replay_v35_D','replay_v35_H']],p[['wide_A','wide_D','wide_H']],atol=1e-8)
        f=pd.read_csv(out/'fits.csv');self.assertTrue((pd.to_datetime(f.train_end)<pd.to_datetime(f.cutoff)).all())
        self.assertFalse(f[f.phase=='test'].test_eval_set_used.fillna(False).any())
        t=pd.read_csv(out/'tuning.csv');self.assertEqual(len(t),54)
        for _,g in t.groupby('season'):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
