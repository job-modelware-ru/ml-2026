import unittest
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


class CeilingAuditTests(unittest.TestCase):
    def test_diagnostic_is_complete_and_explicitly_posthoc(self):
        out=ROOT/'results/joint_strength_ceiling'
        r=json.loads((out/'run.json').read_text())
        self.assertTrue(r['test_used_for_selection'])
        self.assertTrue(r['not_valid_for_confirmatory_claim'])
        p=pd.read_csv(out/'all_test_predictions.csv')
        self.assertEqual(len(p),3198*45)
        self.assertTrue((p.groupby('config_id').size()==3198).all())
        grid=pd.read_csv(out/'hindsight_grid.csv')
        self.assertEqual(len(grid),135)
        self.assertTrue(grid.test_used_for_selection.all())
        self.assertAlmostEqual(r['best_hindsight']['log_loss'],grid.log_loss.min())
