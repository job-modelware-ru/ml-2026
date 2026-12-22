import importlib.util
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
AVAILABLE = importlib.util.find_spec('catboost') is not None
if AVAILABLE:
    from dynamic_market_state import MarketState, gaussian_update, integrate, history_forecasts
    from market_closing_history import CLOSING
    from market_residual import MARKET
    from market_distillation import from_ratios
    from import_lineups import KEYS


@unittest.skipUnless(AVAILABLE, 'Install requirements-catboost.txt')
class DynamicMarketTests(unittest.TestCase):
    def test_joint_update_matches_gaussian_precision_and_is_order_invariant(self):
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(7, 7)); covariance = matrix@matrix.T+np.eye(7)
        mean = rng.normal(size=7); design = rng.normal(size=(4, 7))
        observed = rng.normal(size=4); variance = rng.uniform(.1, 1, 4)
        posterior, cov = gaussian_update(mean, covariance, design, observed, variance)
        precision = np.linalg.inv(covariance)+design.T@np.diag(1/variance)@design
        expected_cov = np.linalg.inv(precision)
        expected_mean = expected_cov@(np.linalg.solve(covariance, mean)+design.T@(observed/variance))
        np.testing.assert_allclose(cov, expected_cov, atol=1e-12)
        np.testing.assert_allclose(posterior, expected_mean, atol=1e-12)
        other_mean, other_cov = gaussian_update(mean, covariance, design[::-1], observed[::-1], variance[::-1])
        np.testing.assert_allclose(other_mean, posterior, atol=1e-12)
        np.testing.assert_allclose(other_cov, cov, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0)

    def test_quadrature_collapses_to_plugin_and_stays_normalized(self):
        mean = np.array([1.2, -.4])
        np.testing.assert_allclose(integrate(mean, np.zeros((2, 2))), from_ratios(mean[None, :])[0], atol=1e-14)
        p = integrate(mean, np.array([[.5, -.01], [-.01, .1]]))
        self.assertTrue(np.isfinite(p).all() and (p>0).all())
        self.assertAlmostEqual(p.sum(), 1)

    def test_current_day_future_prices_and_all_outcomes_cannot_change_forecasts(self):
        frame = pd.DataFrame(dict(league=['x']*5, season=['2022-2023']*5,
            date=pd.to_datetime(['2022-08-01','2022-08-02','2022-08-02','2022-08-03','2022-08-04']),
            home=['a','a','a','b','a'], away=['b','c','d','a','c'], target=['H']*5))
        frame[MARKET] = [.2,.3,.5]; frame[CLOSING] = [.15,.25,.6]
        for source in ['early', 'closing']:
            baseline, _ = history_forecasts(frame, .04, .25, source)
            changed = frame.copy(); changed['target'] = 'A'
            for columns in [MARKET, CLOSING]:
                changed.loc[changed.date>='2022-08-02', columns] = [.6,.25,.15]
            altered, _ = history_forecasts(changed, .04, .25, source)
            pd.testing.assert_frame_equal(baseline.iloc[:3], altered.iloc[:3])
            self.assertFalse(np.allclose(baseline.iloc[3:].plugin_H, altered.iloc[3:].plugin_H))

    def test_new_team_and_long_gap_preserve_covariance(self):
        state = MarketState(.04, .25)
        state.register('a'); state.register('b'); state.advance(pd.Timestamp('2020-01-01'))
        state.update_day([('a','b',np.array([.2,.3,.5]))])
        state.register('new'); state.advance(pd.Timestamp('2021-01-01'))
        self.assertGreater(np.linalg.eigvalsh(state.cov).min(), 0)
        self.assertEqual(state.count['new'], 0)
        for p in state.predict('new','a')[:2]:
            self.assertAlmostEqual(p.sum(), 1)

    def test_closing_archive_preserves_early_benchmark(self):
        old = pd.read_csv(ROOT/'data/market_teacher_history.csv')
        new = pd.read_csv(ROOT/'data/market_state_history.csv')
        joined = old.merge(new, on=KEYS, validate='one_to_one', suffixes=('_old','_new'))
        self.assertEqual(len(joined), 6396)
        for column in MARKET:
            np.testing.assert_allclose(joined[column+'_old'], joined[column+'_new'], atol=2e-16, rtol=0)
        np.testing.assert_allclose(new[CLOSING].sum(axis=1), 1)
        self.assertFalse(new.closing_fallback_to_early.any())

    def test_saved_temporal_selection_covariance_and_probabilities(self):
        out = ROOT/'results/dynamic_market'
        if not (out/'metrics.csv').exists():
            self.skipTest('Full run not complete')
        pred = pd.read_csv(out/'predictions.csv'); self.assertEqual(len(pred), 3198)
        np.testing.assert_allclose(pred[['dynamic_A','dynamic_D','dynamic_H']].sum(axis=1), 1)
        fits = pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        covariance = pd.read_csv(out/'covariance_audit.csv')
        self.assertGreater(covariance.covariance_min_eigenvalue.min(), -1e-9)
        tuning = pd.read_csv(out/'tuning.csv')
        for _, rows in tuning[tuning.policy=='dynamic'].groupby('season'):
            self.assertEqual(int(rows.selected.sum()), 1)
            self.assertAlmostEqual(rows[rows.selected].validation_log_loss.iloc[0], rows.validation_log_loss.min())
        for selected in json.loads((out/'selection.json').read_text()):
            self.assertLess(selected['validation_end'], selected['season'][:4]+'-07-01')
