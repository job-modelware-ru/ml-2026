import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adjusted_players import design_row,squad_strength,causal_features,fit_ratings,ADJUSTED


class AdjustedPlayerTests(unittest.TestCase):
    def fixture(self):
        data=pd.DataFrame(dict(league=['x']*3,season=['2020-2021']*3,
            date=pd.to_datetime(['2020-01-01','2020-02-01','2020-03-01']),
            home=['A']*3,away=['B']*3,game_id=[1,2,3],home_club_id=[1]*3,away_club_id=[2]*3,
            home_xg=[2.,1.,3.],away_xg=[1.,2.,1.],home_expected_xg=[1.]*3,away_expected_xg=[1.]*3))
        starters={(g,c):list(range(1,12)) if c==1 else list(range(12,23)) for g in [1,2,3] for c in [1,2]}
        return data,starters

    def test_joint_teammate_and_opponent_encoding(self):
        row=design_row(range(1,12),range(12,23),1,2,'x')
        self.assertAlmostEqual(sum(v for k,v in row.items() if k.startswith('attack:')),1)
        self.assertAlmostEqual(sum(v for k,v in row.items() if k.startswith('defense:')),1)
        self.assertNotIn('attack:12',row)
        self.assertEqual(row['club_defense:2'],1)
        np.testing.assert_array_equal(squad_strength([100,101],{}),[0,0])

    def test_future_and_same_month_targets_cannot_change_features(self):
        data,starters=self.fixture();base,bounds=causal_features(data,starters,1.)
        changed=data.copy();changed.loc[1:,['home_xg','away_xg']]=50.
        other,_=causal_features(changed,starters,1.)
        pd.testing.assert_frame_equal(base.iloc[:2],other.iloc[:2])
        self.assertEqual(bounds.iloc[1].n_rating_matches,1)
        self.assertTrue((base.iloc[0][ADJUSTED].to_numpy(dtype=float)==0).all())

    def test_stronger_regularization_shrinks_joint_coefficients(self):
        data,starters=self.fixture()
        weak,n=fit_ratings(data,starters,.1)
        strong,m=fit_ratings(data,starters,100.)
        self.assertEqual(n,3);self.assertEqual(m,3)
        self.assertLess(np.linalg.norm(list(strong.values())),np.linalg.norm(list(weak.values())))

    def test_saved_coverage_and_temporal_boundaries(self):
        out=ROOT/'results/adjusted_players';pred=pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(pred),3198)
        for name in ['matched_base','naive','adjusted']:
            q=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all())
            np.testing.assert_allclose(q.sum(1),1)
        fits=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        ratings=pd.read_csv(out/'rating_fits.csv').dropna(subset=['rating_train_end'])
        self.assertTrue((pd.to_datetime(ratings.rating_train_end)<pd.to_datetime(ratings.rating_cutoff)).all())
        tuning=pd.read_csv(out/'tuning.csv')
        for _,g in tuning.groupby('season'):
            best=g.sort_values(['validation_log_loss','rating_alpha'],ascending=[True,False]).iloc[0].rating_alpha
            self.assertEqual(g[g.selected].rating_alpha.tolist(),[best])
