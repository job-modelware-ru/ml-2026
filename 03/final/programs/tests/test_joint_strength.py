import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from joint_strength import vocabulary,design,objective,fit,predict,choose,CONFIGS


class JointStrengthTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame(dict(league=['x']*4,season=['2020-2021']*4,
            date=pd.to_datetime(['2020-01-01','2020-01-08','2020-01-15','2020-01-22']),
            home=['A','B','A','B'],away=['B','A','B','A'],home_goals=[2,1,3,0],away_goals=[0,1,1,2],
            home_xg=[1.8,1.2,2.2,.5],away_xg=[.5,1.,.8,1.5]))

    def test_joint_design_and_analytic_gradient(self):
        d=self.fixture();leagues,teams=vocabulary(d);x=design(d,leagues,teams)
        self.assertTrue((np.asarray(x.sum(1)).ravel()==3).all())
        penalty=np.array([0.,0.,.01,.01,.01,.01])
        y=d[['home_goals','away_goals']].to_numpy().ravel();w=np.ones(8)/8
        start=np.linspace(-.2,.2,x.shape[1])
        error=check_grad(lambda b:objective(b,x,y,w,penalty)[0],lambda b:objective(b,x,y,w,penalty)[1],start)
        self.assertLess(error,1e-6)

    def test_training_guard_and_neutral_unknown_teams(self):
        d=self.fixture();cutoff=pd.Timestamp('2020-02-01')
        m,info=fit(d,cutoff,CONFIGS[0])
        self.assertNotIn(('x','NEW'),m['teams'])
        future=d.iloc[:1].copy();future['home']='NEW'
        matrix=design(future,m['leagues'],m['teams'])
        self.assertEqual(float(matrix[0].sum()),2)
        p=predict(m,future);np.testing.assert_allclose(p.sum(1),1)
        with self.assertRaises(ValueError):fit(d,pd.Timestamp('2020-01-15'),CONFIGS[0])

    def test_saved_selection_is_validation_only(self):
        out=ROOT/'results/joint_strength'
        val=pd.read_csv(out/'validation_predictions.csv');table=pd.read_csv(out/'tuning.csv')
        import json
        selections=json.loads((out/'selection.json').read_text())
        for selection in selections:
            v=val[val.evaluation_season==selection['season']]
            _,best,robust,_=choose(v)
            self.assertEqual(int(best.config_id),int(selection['selected']['config_id']))
            self.assertAlmostEqual(best.temperature,selection['selected']['temperature'])
            self.assertEqual(len(robust),5)
            self.assertLess(pd.to_datetime(v.date).max(),pd.Timestamp(selection['season'][:4]+'-07-01'))
        self.assertEqual(len(table),405)

    def test_saved_coverage_normalization_and_fit_boundaries(self):
        out=ROOT/'results/joint_strength';p=pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(p),3198)
        for name in ['selected','robust','diagnostic_goals','diagnostic_xg']:
            q=p[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy()
            self.assertTrue(np.isfinite(q).all() and (q>0).all())
            np.testing.assert_allclose(q.sum(1),1)
        log=pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(log.train_end)<pd.to_datetime(log.cutoff)).all())
