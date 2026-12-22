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
    from market_residual_student import objective, fit, predict, BASE, FEATURES, MARKET


@unittest.skipUnless(AVAILABLE, 'Install requirements-catboost.txt')
class MarketResidualStudentTests(unittest.TestCase):
    def test_offset_objective_gradient(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(12, 5)); x[:, -1] = 1
        q = rng.dirichlet([2, 3, 4], size=12)
        offset = np.log(rng.dirichlet([2, 3, 4], size=12))
        w = rng.uniform(.1, 1, 12); beta = rng.normal(size=15)*.1
        error = check_grad(lambda b: objective(b, x, q, offset, w, .01)[0],
                           lambda b: objective(b, x, q, offset, w, .01)[1], beta)
        self.assertLess(error, 1e-6)

    def test_baseline_is_exact_and_inference_needs_no_current_prices(self):
        rng = np.random.default_rng(42); n = 30
        frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
        frame['league'] = 'x'; frame['home'] = ['a', 'b', 'c']*10
        frame['away'] = ['b', 'c', 'a']*10; frame['target'] = ['A', 'D', 'H']*10
        frame['date'] = pd.date_range('2022-08-01', periods=n)
        frame[BASE] = rng.dirichlet([2, 3, 4], size=n)
        frame[MARKET] = rng.dirichlet([2, 3, 4], size=n)
        stripped = frame.drop(columns=['target']+MARKET)
        np.testing.assert_array_equal(predict(None, stripped), frame[BASE].to_numpy())
        m = fit(frame.iloc[:24], dict(penalty=.1, half_life=None, market_weight=.5))
        np.testing.assert_array_equal(predict(m, frame.iloc[24:]), predict(m, stripped.iloc[24:]))

    def test_saved_selection_uses_validation_minimum(self):
        out = ROOT/'results/market_residual_student'
        if not (out/'tuning.csv').exists():
            self.skipTest('Full experiment not completed')
        tuning = pd.read_csv(out/'tuning.csv')
        for _, rows in tuning.groupby('season'):
            self.assertEqual(int(rows.selected.sum()), 1)
            self.assertEqual(int(rows.selected_kl.sum()), 1)
            self.assertAlmostEqual(rows[rows.selected].validation_log_loss.iloc[0], rows.validation_log_loss.min())
            self.assertAlmostEqual(rows[rows.selected_kl].validation_kl.iloc[0], rows.validation_kl.min())
        fits = pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        self.assertFalse(fits.current_prices_used.any())
        pred = pd.read_csv(out/'predictions.csv'); self.assertEqual(len(pred), 2132)
