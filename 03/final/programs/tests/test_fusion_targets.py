import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from joint_feature_model import train,MARKET


class ObjectiveTests(unittest.TestCase):
    def test_only_market_supervised_modes_depend_on_past_quotes(self):
        dates = pd.date_range("2020-01-01",periods=60)
        f = pd.DataFrame(dict(date=dates,x=np.sin(np.arange(60)),home_goals=2,
                              away_goals=1,home_xg=1.5,away_xg=1.1))
        f[MARKET] = [.2,.3,.5]
        changed = f.copy()
        changed[MARKET] = [.6,.3,.1]
        for mode in ["mixed","outcome","two_stage"]:
            p,q = [train(g.iloc[:50],f.iloc[50:],["x"],objective=mode,steps=10) for g in [f,changed]]
            self.assertEqual(np.array_equal(p,q),mode=="outcome")
