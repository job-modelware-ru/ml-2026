import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from price_innovation import CLOSE, sequence


class PriceInnovationTests(unittest.TestCase):
    def test_only_earlier_observations_enter_features(self):
        dates = pd.date_range("2020-08-01",periods=8)
        frame = pd.DataFrame(dict(league="epl",season="2020-2021",division=1,date=dates,
                                  home="A",away="B",home_goals=2,away_goals=1,
                                  source_p_A=.2,source_p_D=.3,source_p_H=.5))
        changed = frame.copy()
        changed.loc[4,CLOSE] = [.5,.3,.2]
        changed.loc[4,"home_goals"] = 0
        features = ["strength_prior","draw_prior","home_strength_2","away_goals_8"]
        original = sequence(frame)[features]
        alternative = sequence(changed)[features]
        np.testing.assert_array_equal(original.iloc[:5],alternative.iloc[:5])
        self.assertFalse(np.allclose(original.iloc[5:],alternative.iloc[5:]))
