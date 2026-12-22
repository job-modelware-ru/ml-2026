import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import ROOT,CLASSES
from multileague_service import predict_match,research_results,league_context

class MultiLeagueTests(unittest.TestCase):
    def test_predictions_match_both_leagues_and_all_training_modes(self):
        saved=pd.read_csv(ROOT/'results/transfer/predictions.csv')
        for league in ['bundesliga','laliga']:
            for season in ['2022-2023','2023-2024','2024-2025']:
                row=saved[(saved.league==league)&(saved.season==season)&(saved.model=='transfer_elo')].iloc[-1]
                for group in ['elo','form']:
                    result=predict_match(league,season,row.date,row.home,row.away,group)
                    for model in result['models']:
                        reference=saved[(saved.league==league)&(saved.season==season)&(saved.home==row.home)&(saved.away==row.away)&(saved.model==model['training']+'_'+group)].iloc[0]
                        np.testing.assert_allclose([model['probabilities'][c] for c in CLASSES],reference[CLASSES].to_numpy(dtype=float),rtol=1e-7)
                        self.assertLess(model['trained_through'],row.date)
                    self.assertLess(result['history_through'],row.date)

    def test_draw_rule_changes_only_transfer_decision(self):
        args=('laliga','2024-2025','2025-05-25','Barcelona','Real Madrid','form')
        normal=predict_match(*args)
        weighted=predict_match(*args,draw_rule=True)
        for a,b in zip(normal['models'],weighted['models']):
            self.assertEqual(a['probabilities'],b['probabilities'])
            if a['training']!='transfer':self.assertEqual(a,b)
        self.assertGreaterEqual(weighted['models'][0]['draw_weight'],1)

    def test_validation_and_research_filters(self):
        self.assertEqual(set(league_context()),{'epl','bundesliga','laliga'})
        for league in ['bundesliga','laliga']:
            for season in ['all','2024-2025']:
                self.assertEqual(len(research_results(league,season)['metrics']),9)
        for args in [('unknown','2024-2025','2025-05-25','a','b'),('laliga','2024-2025','2026-10-11','Barcelona','Real Madrid'),('bundesliga','2024-2025','2025-05-17','Liverpool','Bayern Munich')]:
            with self.assertRaises(ValueError):predict_match(*args)
        with self.assertRaises(ValueError):research_results('epl')
        with self.assertRaises(ValueError):predict_match('laliga','2024-2025','2025-05-25','Barcelona','Real Madrid',draw_rule=True)

if __name__=='__main__':unittest.main()
