import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
AVAILABLE = importlib.util.find_spec('catboost') is not None
if AVAILABLE:
    from market_distillation import (FEATURES, MARKET, MEMORY, objective, log_ratios,
        from_ratios, market_memory, fit_soft, predict_soft, new_tree, tree_pool)


@unittest.skipUnless(AVAILABLE, 'Install requirements-catboost.txt')
class MarketDistillationTests(unittest.TestCase):
    def test_soft_objective_gradient(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(12, 5)); x[:, -1] = 1
        q = rng.dirichlet([2, 3, 4], size=12); w = rng.uniform(.1, 1, 12)
        beta = rng.normal(size=15)*.1
        error = check_grad(lambda b: objective(b, x, q, w, .03)[0],
                           lambda b: objective(b, x, q, w, .03)[1], beta)
        self.assertLess(error, 1e-6)

    def test_market_ratio_roundtrip(self):
        q = np.random.default_rng(42).dirichlet([1, 2, 3], size=100)
        np.testing.assert_allclose(from_ratios(log_ratios(q)), q, atol=1e-14)

    def test_memory_freezes_whole_day_and_future_prices(self):
        frame = pd.DataFrame(dict(league=['x']*5, season=['2022-2023']*5,
            date=pd.to_datetime(['2022-08-01', '2022-08-02', '2022-08-02', '2022-08-03', '2022-08-04']),
            home=['a', 'a', 'a', 'b', 'a'], away=['b', 'c', 'd', 'a', 'c']))
        frame[MARKET] = [.2, .3, .5]
        baseline = market_memory(frame)
        changed = frame.copy(); changed.loc[changed.date>='2022-08-02', MARKET] = [.6, .3, .1]
        altered = market_memory(changed)
        pd.testing.assert_frame_equal(baseline.iloc[:3], altered.iloc[:3])
        same_day = baseline[baseline.date==pd.Timestamp('2022-08-02')]
        self.assertEqual(same_day.memory_strength_mean.nunique(), 1)
        self.assertEqual(same_day.memory_history_diff.nunique(), 1)
        self.assertFalse(np.allclose(baseline.iloc[3:][MEMORY], altered.iloc[3:][MEMORY]))

    def test_inference_has_no_target_or_current_price_dependency(self):
        rng = np.random.default_rng(42); n = 45
        frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
        frame['league'] = 'x'; frame['home'] = ['a', 'b', 'c']*15
        frame['away'] = ['b', 'c', 'a']*15
        frame['target'] = ['A', 'D', 'H']*15
        frame['date'] = pd.date_range('2022-08-01', periods=n)
        frame[MARKET] = rng.dirichlet([2, 3, 4], size=n)
        m = fit_soft(frame.iloc[:36], dict(penalty=.01, half_life=None))
        test = frame.iloc[36:].copy(); test['home'] = 'never_seen'
        stripped = test.drop(columns=MARKET+['target'])
        np.testing.assert_array_equal(predict_soft(m, test), predict_soft(m, stripped))
        tree = new_tree(dict(depth=3, l2_leaf_reg=10), 5)
        tree.fit(tree_pool(frame.iloc[:36], True))
        np.testing.assert_array_equal(tree.predict(tree_pool(test)), tree.predict(tree_pool(stripped)))

    def test_saved_selection_temporal_boundaries(self):
        out = ROOT/'results/market_distillation'
        if not (out/'fits.csv').exists():
            self.skipTest('Full experiment not completed')
        fits = pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        self.assertFalse(fits.current_prices_used.any())
        self.assertFalse(fits.test_eval_set_used.any())
        pred = pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(pred), 2132)
        self.assertEqual(set(pred.season), {'2023-2024', '2024-2025'})
        for name in ['student', 'soft', 'tree', 'outcome', 'no_memory', 'memory']:
            p = pred[[f'{name}_{c}' for c in ['A', 'D', 'H']]].to_numpy()
            self.assertTrue(np.isfinite(p).all() and (p>0).all())
            np.testing.assert_allclose(p.sum(axis=1), 1)
