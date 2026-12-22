import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from draw_experiment import corrected_probabilities,decisions,fit_team_model,rates
from advanced_experiment import goal_probabilities

class DrawModelTests(unittest.TestCase):
    def test_low_score_correction_symmetry_and_direction(self):
        h,a=np.array([1.,2.]),np.array([1.,.8])
        raw=goal_probabilities(h,a)
        np.testing.assert_allclose(corrected_probabilities(h,a,0),raw)
        fixed=corrected_probabilities(h,a,-.05)
        self.assertTrue((fixed[:,1]>raw[:,1]).all())
        np.testing.assert_allclose(fixed.sum(axis=1),1)
        swapped=corrected_probabilities(a,h,-.05)
        np.testing.assert_allclose(fixed[:,0],swapped[:,2])
        np.testing.assert_allclose(fixed[:,1],swapped[:,1])
        with self.assertRaises(ValueError):corrected_probabilities(h,a,1.)

    def test_decision_weight_does_not_change_probability(self):
        p=np.array([[.3,.25,.45]])
        original=p.copy()
        self.assertEqual(decisions(p,1)[0],'H')
        self.assertEqual(decisions(p,2)[0],'D')
        np.testing.assert_array_equal(p,original)

    def test_unseen_team_has_finite_rates(self):
        df=pd.DataFrame({'date':pd.to_datetime(['2020-01-01','2020-01-02']), 'home':['a','b'],'away':['b','a'],'home_goals':[1,2],'away_goals':[0,1]})
        model=fit_team_model(df,.1,None)
        new=df.iloc[:1].copy()
        new['home']='unknown'
        h,a=rates(model,new)
        self.assertTrue(np.isfinite(h).all() and np.isfinite(a).all())
        self.assertTrue((h>0).all() and (a>0).all())

if __name__=='__main__':unittest.main()
