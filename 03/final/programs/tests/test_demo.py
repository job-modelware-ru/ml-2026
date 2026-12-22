import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import ROOT,CLASSES
from demo_server import predict

class HistoricalDemoTests(unittest.TestCase):
    def test_live_inference_matches_saved_backtest(self):
        elo=pd.read_csv(ROOT/'results/advanced/predictions.csv')
        row=elo[(elo.season=='epl_2024-2025')&(elo.model=='elo')].iloc[0]
        result=predict(row.season,row.date,row.home,row.away)
        np.testing.assert_allclose([result['elo'][c] for c in CLASSES],row[CLASSES].to_numpy(dtype=float),rtol=1e-7)
        team=pd.read_csv(ROOT/'results/draws/predictions.csv')
        stored=team[(team.season==row.season)&(team.home==row.home)&(team.away==row.away)&(team.model=='team_poisson_refit')].iloc[0]
        np.testing.assert_allclose([result['team_poisson'][c] for c in CLASSES],stored[CLASSES].to_numpy(dtype=float),rtol=1e-7)
        self.assertLess(result['trained_through'],row.date)
        self.assertLess(result['history_through'],row.date)
        rolling=pd.read_csv(ROOT/'results/rolling/predictions.csv')
        # A later fixture verifies an actually updated snapshot, not only initial fitting.
        later=rolling[(rolling.season==row.season)&(rolling.model=='validation_selected')].iloc[-1]
        updated=predict(later.season,later.date,later.home,later.away)
        np.testing.assert_allclose([updated['team_poisson_updated'][c] for c in CLASSES],later[CLASSES].to_numpy(dtype=float),rtol=1e-6)
        self.assertLess(updated['updated_trained_through'],later.date)

    def test_invalid_historical_requests_rejected(self):
        for season,date,home,away in [('epl_2024-2025','2025-05-25','Arsenal','Arsenal'),('epl_2024-2025','2026-10-04','Arsenal','Liverpool'),('epl_2024-2025','2025-05-25','Unknown','Arsenal')]:
            with self.assertRaises(ValueError):predict(season,date,home,away)

if __name__=='__main__':unittest.main()
