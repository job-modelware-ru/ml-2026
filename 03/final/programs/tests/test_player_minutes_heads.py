import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from player_minutes_heads import enforce


class PlayerMinutesTests(unittest.TestCase):
    def test_proj_satisfies_lineup_and_minutes_constraints(self):
        roles = np.repeat(["keeper","defender","midfield","attack"],[2,7,7,5])
        ids = np.arange(1,len(roles)+1)
        p,minutes,xi = enforce(ids,roles,(1,4,3,3),np.linspace(.2,.8,len(ids)),
                            np.full(len(ids),.8),np.full(len(ids),75.),np.full(len(ids),30.))
        self.assertEqual(len(xi),11)
        self.assertEqual(sum(roles[i-1]=="keeper" for i in xi),1)
        self.assertAlmostEqual(sum(p.values()),11)
        self.assertAlmostEqual(sum(minutes.values()),990)
        self.assertLessEqual(max(minutes.values()),90)

    def test_oracle_starts_are_fixed(self):
        ids = np.arange(1,16)
        actual = set(ids[4:])
        p,minutes,xi = enforce(ids,np.repeat("midfield",15),(1,4,3,3),np.full(15,.6),
                               np.full(15,.3),np.full(15,76.),np.full(15,23.),actual)
        self.assertEqual(xi,actual)
        self.assertEqual({i for i,prob in p.items() if prob==1},actual)
        self.assertAlmostEqual(sum(minutes.values()),990)


if __name__=="__main__":
    unittest.main()
