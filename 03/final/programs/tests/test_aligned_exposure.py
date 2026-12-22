import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]


class AlignedExposureTests(unittest.TestCase):
    def test_saved_aligned_selection_and_causal_warmup(self):
        out=ROOT/'results/aligned_exposure'
        if not (out/'run.json').exists():self.skipTest('Aligned run incomplete')
        fits=pd.read_csv(out/'projection_fits.csv');valid=fits.n_train>0
        self.assertTrue((pd.to_datetime(fits.loc[valid,'train_end'])<pd.to_datetime(fits.loc[valid,'cutoff'])).all())
        self.assertTrue(fits.loc[~valid,'fallback'].all());self.assertLess(fits.month.min(),'2020-01')
        ridge=pd.read_csv(out/'fits.csv');self.assertEqual(set(ridge.exposure),{'history','availability'})
        self.assertTrue((pd.to_datetime(ridge.train_end)<pd.to_datetime(ridge.cutoff)).all())
        self.assertLess(ridge.normal_equation_residual.max(),1e-5)
        tuning=pd.read_csv(out/'tuning.csv');self.assertEqual(len(tuning),21)
        for _,g in tuning.groupby('season'):
            self.assertEqual(g.selected.sum(),1);self.assertAlmostEqual(g[g.selected].validation_log_loss.iloc[0],g.validation_log_loss.min())
        run=json.loads((out/'run.json').read_text());self.assertEqual(run['protocol'],'11.1');self.assertFalse(run['current_XI_or_minutes_used'])

    def test_same_fixtures_and_unmodified_later_minute_forecasts(self):
        out=ROOT/'results/aligned_exposure'
        if not (out/'run.json').exists():self.skipTest('Aligned run incomplete')
        pred=pd.read_csv(out/'predictions.csv');old=pd.read_csv(ROOT/'results/player_market/predictions.csv')
        keys=['league','season','date','home','away'];aligned=pred.merge(old,on=keys,validate='one_to_one',suffixes=('_new','_old'))
        self.assertEqual(len(aligned),3198)
        np.testing.assert_allclose(aligned[['v10_A','v10_D','v10_H']],aligned[['player_A','player_D','player_H']],atol=1e-15)
        pd.testing.assert_frame_equal(pd.read_csv(out/'coverage.csv'),pd.read_csv(ROOT/'results/availability_projection/coverage.csv'))
        for name in ['projection','v10','no_availability']:
            p=pred[[f'{name}_{c}' for c in ['A','D','H']]].to_numpy();self.assertTrue((p>0).all());np.testing.assert_allclose(p.sum(1),1)
