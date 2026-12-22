import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from hierarchical_outcomes import compose,components,FEATURES,binary_data


class HierarchicalTests(unittest.TestCase):
    def test_exact_factorization_for_each_outcome(self):
        p=compose(np.array([.2,.3,.4]),np.array([.1,.6,.8]))
        np.testing.assert_allclose(p.sum(1),1)
        for y in [np.array([0,1,2]),np.array([2,0,1])]:
            d,w=components(p,y)
            np.testing.assert_allclose(d+w,-np.log(p[np.arange(3),y]))
            self.assertTrue((w[y==1]==0).all())

    def test_reconstruct_original_probabilities(self):
        p=np.array([[.2,.3,.5],[.6,.1,.3]])
        np.testing.assert_allclose(compose(p[:,1],p[:,2]/(p[:,0]+p[:,2])),p)

    def test_winner_training_excludes_draws_and_market(self):
        frame=pd.DataFrame({'target':['A','D','H']})
        part,y=binary_data(frame,'winner')
        self.assertEqual(part.index.tolist(),[0,2])
        self.assertEqual(y.tolist(),[0,1])
        self.assertFalse(any('market' in c or 'odds' in c for c in FEATURES))

    def test_saved_temporal_splits_and_tuning(self):
        out=ROOT/'results/hierarchical_outcomes'
        fits=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        tuning=pd.read_csv(out/'tuning.csv')
        for _,g in tuning.groupby(['season','kind']):
            best=g.sort_values(['validation_log_loss','C']).iloc[0].C
            self.assertEqual(g[g.selected].C.tolist(),[best])
        pred=pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(pred),3198)
        for name in ['hierarchical','draw_only','winner_only']:
            p=pred[[name+'_'+c for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(p).all() and (p>0).all())
            np.testing.assert_allclose(p.sum(1),1)
