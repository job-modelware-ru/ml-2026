import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import make_features, FEATURES

class CausalityTests(unittest.TestCase):
    def test_future_and_same_day_results_do_not_change_features(self):
        df = pd.DataFrame({'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02','2020-01-03']), 'home':['a','a','b','a'],'away':['b','b','a','b'],'home_goals':[1,2,0,1],'away_goals':[0,0,2,1]})
        before = make_features(df)
        changed = df.copy()
        changed.loc[1:,'home_goals'] = 10
        after = make_features(changed)
        pd.testing.assert_frame_equal(before.loc[:2,FEATURES],after.loc[:2,FEATURES])
        self.assertNotEqual(before.loc[3,'elo_diff'],after.loc[3,'elo_diff'])

if __name__=='__main__': unittest.main()
