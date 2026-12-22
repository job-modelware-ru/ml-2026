import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from joint_feature_model import train,MARKET


class JointFeatureTests(unittest.TestCase):
    def test_test_targets_never_enter_prediction(self):
        dates = pd.date_range("2020-01-01",periods=60)
        frame = pd.DataFrame(dict(date=dates,feature=np.sin(np.arange(60)),home_goals=2,
                                  away_goals=1,home_xg=1.5,away_xg=1.1))
        frame[MARKET] = [.2,.3,.5]
        past,test = frame.iloc[:50],frame.iloc[50:].copy()
        initial = train(past,test,["feature"])
        test[MARKET] = [.8,.1,.1]
        test[["home_goals","away_goals","home_xg","away_xg"]] = [0,4,.1,3.]
        np.testing.assert_array_equal(initial,train(past,test,["feature"]))
        np.testing.assert_allclose(initial.sum(axis=1),1)
