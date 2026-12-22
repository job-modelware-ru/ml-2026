import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from final_model import replay


class FinalReleaseTests(unittest.TestCase):
    def test_replay_retrains_only_on_past_and_matches_saved_forecast(self):
        result=replay('epl','2024-08-16','Manchester Utd','Fulham')
        self.assertTrue(result['saved_forecast_verified'])
        self.assertFalse(result['market_used'])
        self.assertLess(result['train_end'],result['cutoff'])
        self.assertAlmostEqual(sum(result['probabilities'].values()),1)
