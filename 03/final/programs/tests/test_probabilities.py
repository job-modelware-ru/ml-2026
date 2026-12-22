import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from advanced_experiment import goal_probabilities, temperature_scale

class ProbabilityTests(unittest.TestCase):
    def test_poisson_symmetry_and_normalization(self):
        p=goal_probabilities(np.array([1.,2.,.1]),np.array([1.,.5,3.]))
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertAlmostEqual(p[0,0],p[0,2])
        reverse=goal_probabilities(np.array([1.,.5,3.]),np.array([1.,2.,.1]))
        np.testing.assert_allclose(p[:,0],reverse[:,2])
        np.testing.assert_allclose(p[:,1],reverse[:,1])

    def test_temperature_identity_and_softening(self):
        p=np.array([[.1,.2,.7]])
        np.testing.assert_allclose(temperature_scale(p,1),p)
        softer=temperature_scale(p,2)
        self.assertLess(softer.max(),p.max())
        np.testing.assert_allclose(softer.sum(axis=1),1)

if __name__=='__main__': unittest.main()
