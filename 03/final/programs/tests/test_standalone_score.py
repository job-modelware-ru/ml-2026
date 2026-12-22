import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from standalone_score import FEATURES, LABEL, build, distribution


class StandaloneScoreTests(unittest.TestCase):
    def test_feature_clock(self):
        games = pd.DataFrame(dict(league="epl",season="2025-2026",division=1,
            date=pd.date_range("2025-09-01",periods=3), home="A", away="B",
            source_p_A=.2,source_p_D=.3,source_p_H=.5,home_goals=2,away_goals=0))
        changed = games.copy()
        changed.loc[1,["source_p_A","source_p_H","home_goals"]] = [.5,.2,0]
        before,_ = build(games)
        after,_ = build(changed)
        np.testing.assert_array_equal(before.loc[:1,FEATURES],after.loc[:1,FEATURES])
        self.assertNotEqual(before.loc[2,"strength"],after.loc[2,"strength"])
        self.assertNotEqual(before.loc[2,"home_attack"],after.loc[2,"home_attack"])

    def test_independent_symmetric_score(self):
        coef = np.zeros((len(FEATURES),2))
        p = distribution(np.ones((1,len(FEATURES))),coef)[0]
        self.assertAlmostEqual(p.sum(),1)
        self.assertAlmostEqual(p[LABEL==0].sum(),p[LABEL==2].sum())
        grid = p.reshape(13,13)
        np.testing.assert_allclose(grid,np.outer(grid.sum(axis=1),grid.sum(axis=0)))
