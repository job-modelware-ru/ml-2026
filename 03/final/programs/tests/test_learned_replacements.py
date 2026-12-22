import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from learned_replacements import replacement


class ReplacementTests(unittest.TestCase):
    def test_role_change_and_capacity(self):
        base = {1:np.array([1.,1.,90.]),2:np.array([1.,.8,80.]),3:np.array([.4,.1,10.]),
                4:np.array([.5,.4,45.])}
        roles = {1:"Centre-Forward",2:"Centre-Forward",3:"Central Midfield",4:"Goalkeeper"}
        result,changes = replacement(base,{1},roles,[],np.zeros(12))
        self.assertEqual(result[1].sum(),0)
        self.assertAlmostEqual(result[2][2],90)
        self.assertAlmostEqual(result[3][2],90)
        self.assertAlmostEqual(result[4][2],45)
        self.assertAlmostEqual(sum(m for _,_,m in changes),90)
