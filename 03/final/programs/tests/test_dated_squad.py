import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dated_squad import adjust,project


class DatedSquadTests(unittest.TestCase):
    def test_goalkeeper_replacement_and_simultaneous_absence(self):
        base = {1:np.array([.9,.8,72.]),2:np.array([.2,.2,18.]),3:np.array([.9,.8,72.])}
        roles = {1:"Goalkeeper",2:"Goalkeeper",3:"Centre-Forward"}
        after,changes = adjust(base,{1},roles)
        self.assertEqual(changes,[(1,2,72.)])
        self.assertEqual(after[2][2],90)
        self.assertEqual(after[1].sum(),0)
        self.assertEqual(base[1][2],72)
        _,changes = adjust(base,{1,2},roles)
        self.assertTrue(all(receiver==0 for _,receiver,_ in changes))

    def test_future_lineup_excluded(self):
        day = pd.Timestamp("2025-02-13")
        games = [(day-pd.Timedelta(days=1),{1:90},{1}),(day,{2:90},{2})]
        self.assertEqual(set(project(games,day)),{1})
