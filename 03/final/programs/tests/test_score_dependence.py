import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from score_dependence_experiment import CLASSES, ROOT, corrected


class ScoreDependenceTests(unittest.TestCase):
    def test_dc_matches_explicit_score_table(self):
        h,a,rho = 1.7,1.1,-.1
        goals = np.arange(30)
        table = np.outer(poisson.pmf(goals,h),poisson.pmf(goals,a))
        table[0,0] *= 1-h*a*rho
        table[1,0] *= 1+a*rho
        table[0,1] *= 1+h*rho
        table[1,1] *= 1-rho
        expected = [np.triu(table,1).sum(),table.trace(),np.tril(table,-1).sum()]
        np.testing.assert_allclose(corrected((np.array([h]),np.array([a])),('dc',rho,0.))[0],expected,atol=1e-12)

    def test_extreme_rates_keep_positive_normalized_probabilities(self):
        rates = np.array([.1,5.,10.]),np.array([7.,.1,10.])
        for spec in [('dc',.15,.1),('dc',-.15,-.1),('bivariate',.30,0.)]:
            p = corrected(rates,spec)
            self.assertTrue((p>0).all())
            np.testing.assert_allclose(p.sum(axis=1),1.)

    def test_holdout_control_and_chronology(self):
        root = ROOT/'results/score_dependence'
        pred = pd.read_csv(root/'predictions.csv')
        self.assertEqual(len(pred),3198*4)
        reference = pred[pred.model=='independent']
        np.testing.assert_allclose(reference[CLASSES],reference[[f'dynamic_{c}' for c in CLASSES]],rtol=1e-9,atol=1e-10)
        selected = pd.read_csv(root/'selection.csv')
        self.assertTrue((selected.fit_end<selected.validation_end).all())
        self.assertTrue((selected.validation_end<selected.test_start).all())
