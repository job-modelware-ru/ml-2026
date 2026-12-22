import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rolling_experiment import rolling_predict

class RollingTests(unittest.TestCase):
    def test_updates_use_only_strictly_prior_days(self):
        history=pd.DataFrame({'date':pd.to_datetime(['2020-01-01','2020-01-02']), 'home':['a','b'],'away':['b','a'],'home_goals':[1,2],'away_goals':[0,1]})
        fixtures=pd.DataFrame({'date':pd.to_datetime(['2020-01-03','2020-01-03','2020-01-11']), 'home':['a','b','a'],'away':['b','a','b'],'home_goals':[1,0,2],'away_goals':[0,1,0]})
        p,ledger=rolling_predict(history,fixtures,.1,None,7)
        changed=fixtures.copy()
        changed.loc[:,'home_goals']=9
        other,_=rolling_predict(history,changed,.1,None,7)
        np.testing.assert_allclose(p[:2],other[:2])
        self.assertFalse(np.allclose(p[2],other[2]))
        self.assertEqual(list(ledger.n_train),[2,4])
        self.assertTrue((pd.to_datetime(ledger.train_max_date)<pd.to_datetime(ledger.forecast_date)).all())

if __name__=='__main__':unittest.main()
