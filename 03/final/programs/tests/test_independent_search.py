import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from independent_search import sample_weights,choose_ensemble,COLUMNS


class IndependentSearchTests(unittest.TestCase):
    def test_recency_weights_have_unit_mean_and_known_half_life(self):
        data=pd.DataFrame({'date':pd.to_datetime(['2020-01-01','2020-12-31'])})
        w=sample_weights(data,365)
        self.assertAlmostEqual(w.mean(),1)
        self.assertAlmostEqual(w[1]/w[0],2)
        np.testing.assert_array_equal(sample_weights(data,None),[1,1])

    def test_mixture_can_reject_harmful_components(self):
        good=np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])
        bad=np.ones((3,3))/3
        best,rows=choose_ensemble({'logistic':good,'score':bad,'boost':bad},np.arange(3))
        self.assertEqual(best['logistic_weight'],1)
        self.assertEqual(sum(r['selected'] for r in rows),1)
        for r in rows:
            self.assertAlmostEqual(r['logistic_weight']+r['score_weight']+r['boost_weight'],1)

    def test_saved_temporal_splits_and_no_market_features(self):
        self.assertFalse(any('market' in c or 'odds' in c for c in COLUMNS))
        out=ROOT/'results/independent_search'
        p=pd.read_csv(out/'predictions.csv');self.assertEqual(len(p),3198)
        for name in ['search','logistic','score','boost']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all())
            np.testing.assert_allclose(q.sum(1),1)
        f=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(f.train_end)<pd.to_datetime(f.cutoff)).all())
        mix=pd.read_csv(out/'ensemble_tuning.csv')
        for _,g in mix.groupby('season'):
            self.assertEqual(int(g.selected.sum()),1)
            self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
