import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from market_calibration import CLASSES, MARKET, ROOT, calibration_objective, fit_calibration, predict


class MarketCalibrationTests(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(17)
        log_q = np.log(rng.dirichlet([2, 3, 4], 30))
        args = (log_q, rng.integers(3, size=30))
        error = check_grad(lambda w: calibration_objective(w, *args)[0],
                           lambda w: calibration_objective(w, *args)[1], [1.2, .1, .2, -.1])
        self.assertLess(error, 1e-6)

    def test_already_calibrated_frequencies_preserve_market(self):
        frame = pd.DataFrame(np.tile([.5, .2, .3], (100, 1)), columns=MARKET)
        frame['target'] = [CLASSES[0]]*50 + [CLASSES[1]]*20 + [CLASSES[2]]*30
        p = predict(frame, fit_calibration(frame))
        np.testing.assert_allclose(p, frame[MARKET], atol=1e-9)

    def test_saved_selected_forecast_is_exact_calibration(self):
        frame = pd.read_csv(ROOT/'results/market_calibration/predictions.csv')
        keys = ['league', 'season', 'date', 'home', 'away']
        self.assertEqual(len(frame), 4*1066)
        self.assertFalse(frame.duplicated(keys+['model']).any())
        self.assertEqual(set(frame.season), {'2024-2025'})
        baseline = frame[frame.model == 'calibrated'].set_index(keys)
        selected = frame[frame.model == 'selected'].set_index(keys).reindex(baseline.index)
        np.testing.assert_array_equal(selected[CLASSES], baseline[CLASSES])
        np.testing.assert_allclose(frame[CLASSES].sum(axis=1), 1.)
