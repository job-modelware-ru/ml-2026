import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from whole_lineup import sample,N


class WholeLineupTests(unittest.TestCase):
    def test_squad_constraints_and_departure(self):
        day = pd.Timestamp("2024-01-15")
        teams = []
        roles = ["keeper"]+["defender"]*4+["midfield"]*3+["attack"]*3
        for offset in [0,11]:
            teams.append((day-pd.Timedelta(days=14-offset),dict(zip(range(offset,offset+11),roles))))
        member = dict.fromkeys(range(22),1)
        member[0] = 2
        squads = sample(teams,day,np.random.default_rng(42),member,1)
        self.assertEqual(squads.shape,(N,11))
        for xi in squads:
            self.assertEqual(len(set(xi)),11)
            self.assertIn(11,xi)
            self.assertNotIn(0,xi)
            self.assertEqual(sorted(roles[i%11] for i in xi),sorted(roles))

    def test_no_history(self):
        self.assertIsNone(sample([],pd.Timestamp("2024-01-01"),np.random.default_rng(42),{},1))
