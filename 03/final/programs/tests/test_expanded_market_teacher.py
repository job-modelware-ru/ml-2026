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
    from market_distillation import MARKET, kl
    from import_lineups import KEYS


@unittest.skipUnless(AVAILABLE, 'Install requirements-catboost.txt')
class ExpandedMarketTeacherTests(unittest.TestCase):
    def test_new_history_preserves_frozen_evaluation_prices(self):
        history = pd.read_csv(ROOT/'data/market_teacher_history.csv')
        frozen = pd.read_csv(ROOT/'results/market_backtest/market_matches.csv')
        self.assertEqual(len(history), 6396)
        self.assertFalse(history.duplicated(KEYS).any())
        joined = frozen[KEYS+MARKET].merge(history, on=KEYS, validate='one_to_one', suffixes=('_old', '_new'))
        self.assertEqual(len(joined), 3198)
        for column in MARKET:
            np.testing.assert_allclose(joined[column+'_old'], joined[column+'_new'], rtol=0, atol=2e-16)
        manifest = json.loads((ROOT/'data/market_teacher_manifest.json').read_text())
        self.assertEqual(len(manifest['sources']), 9)
        self.assertEqual(sum(r['n'] for r in manifest['audits']), 3198)
        self.assertTrue(all(r['score_mismatches']==r['date_mismatches']==r['unmatched']==0 for r in manifest['audits']))

    def test_full_run_and_market_distance_recompute(self):
        out = ROOT/'results/expanded_market_teacher'
        if not (out/'metrics.csv').exists():
            self.skipTest('Expanded run not complete')
        pred = pd.read_csv(out/'predictions.csv')
        self.assertEqual(len(pred), 3198)
        q = pred[MARKET].to_numpy(); p = pred[['tree_A', 'tree_D', 'tree_H']].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1)
        row = pd.read_csv(out/'metrics.csv').query("scope=='all' and model=='tree'").iloc[0]
        self.assertAlmostEqual(row.kl_market, kl(q, p).mean(), places=12)
        fits = pd.read_csv(out/'fits.csv')
        self.assertTrue((pd.to_datetime(fits.train_end)<pd.to_datetime(fits.cutoff)).all())
        self.assertFalse(fits.current_prices_used.any())
        self.assertFalse(fits.test_eval_set_used.any())
        for s in json.loads((out/'selection.json').read_text()):
            self.assertLess(s['fit_end'], s['validation_start'])
            self.assertLess(s['validation_end'], s['season'][:4]+'-07-01')
            self.assertGreaterEqual(s['n_fit'], 1066)
