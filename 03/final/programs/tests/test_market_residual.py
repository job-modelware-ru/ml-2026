import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from market_residual import CLASSES, KEYS, ROOT, objective, select


class MarketResidualTests(unittest.TestCase):
    def test_optimizer_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(12)
        x = np.column_stack([rng.normal(size=(13, 3)), np.ones(13)])
        offset = rng.normal(size=(13, 3))
        labels = rng.integers(3, size=13)
        args = (x, offset, labels, .17)
        error = check_grad(lambda w: objective(w, *args)[0],
                           lambda w: objective(w, *args)[1], rng.normal(size=12))
        self.assertLess(error, 1e-6)

    def test_validation_can_keep_market_or_select_correction(self):
        rows = [{'penalty': None, 'validation_log_loss': 1.},
                {'penalty': 10., 'validation_log_loss': 1. + 1e-14},
                {'penalty': 1., 'validation_log_loss': 1.01}]
        self.assertIsNone(select(rows, True))
        self.assertEqual(select(rows, False), 10.)
        rows[2]['validation_log_loss'] = .99
        self.assertEqual(select(rows, True), 1.)

    def test_saved_market_forecasts_align_and_selected_preserves_them(self):
        frame = pd.read_csv(ROOT/'results/market_residual/predictions.csv')
        self.assertEqual(set(frame.season), {'2024-2025'})
        self.assertEqual(len(frame), 3198)
        self.assertFalse(frame.duplicated(KEYS + ['model']).any())
        np.testing.assert_allclose(frame[CLASSES].sum(axis=1), 1.)
        reference = frame[frame.model == 'market'].set_index(KEYS)
        selected = frame[frame.model == 'selected'].set_index(KEYS).reindex(reference.index)
        np.testing.assert_array_equal(reference[CLASSES], selected[CLASSES])
        old = pd.read_csv(ROOT/'results/market_backtest/market_matches.csv').set_index(KEYS).reindex(reference.index)
        np.testing.assert_array_equal(old.target, reference.target)
        np.testing.assert_array_equal(old[[f'early_market_p_{c}' for c in CLASSES]], reference[CLASSES])
