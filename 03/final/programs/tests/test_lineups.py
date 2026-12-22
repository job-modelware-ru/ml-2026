import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from experiment import CLASSES, ROOT
from import_lineups import KEYS, build_features, digest
from lineup_experiment import GROUPS


class LineupTests(unittest.TestCase):
    def test_same_day_player_performance_and_scores_cannot_change_features(self):
        fixtures = pd.DataFrame([
            (1,'2025-01-01',1,2,'A','B',2,0,'H'),
            (2,'2025-01-02',1,3,'A','C',0,0,'D'),
            (3,'2025-01-02',2,4,'B','D',0,1,'A'),
            (4,'2025-01-03',1,2,'A','B',1,1,'D'),
        ], columns=['game_id','date','home_club_id','away_club_id','home','away','home_goals','away_goals','target'])
        fixtures = fixtures.assign(league='epl',season='2024-2025',date=pd.to_datetime(fixtures.date))
        starters = {(r.game_id,club):list(range(club*100,club*100+11))
                    for r in fixtures.itertuples() for club in [r.home_club_id,r.away_club_id]}
        app = {1:[(100,90,2)],2:[(100,90,1)],3:[(200,90,0)]}
        before = build_features(fixtures,starters,app).set_index('game_id')
        changed = fixtures.copy()
        changed.loc[changed.game_id==2,['home_goals','target']] = [7,'H']
        after = build_features(changed,starters,{**app,2:[(100,90,8)]}).set_index('game_id')
        cols = GROUPS['full_lineup']
        pd.testing.assert_frame_equal(before.loc[[1,2,3],cols],after.loc[[1,2,3],cols])
        self.assertGreater(after.loc[4,'production_diff'],before.loc[4,'production_diff'])
        self.assertNotEqual(after.loc[4,'residual_diff'],before.loc[4,'residual_diff'])
        self.assertEqual(before.loc[2,'continuity_diff'], .5)

    def test_duplicate_starter_is_incomplete_and_does_not_enter_model_sample(self):
        frame = pd.DataFrame([{'game_id':1,'date':pd.Timestamp('2025-01-01'),'league':'epl','season':'2024-2025',
                               'home_club_id':1,'away_club_id':2,'home':'A','away':'B','home_goals':1,'away_goals':0,'target':'H'}])
        x = build_features(frame,{(1,1):[100]*11,(1,2):list(range(200,211))},{})
        self.assertFalse(bool(x.lineup_complete.iloc[0]))

    def test_published_data_and_prediction_sets(self):
        manifest = json.loads((ROOT/'data/lineup_manifest.json').read_text(encoding='utf-8'))
        path = ROOT/'data/lineup_features.csv'
        self.assertEqual(digest(path),manifest['sha256'])
        fixtures = pd.read_csv(path)
        self.assertEqual(len(fixtures),7462)
        self.assertEqual(int(fixtures.lineup_complete.sum()),7459)
        expected = fixtures[(fixtures.season=='2025-2026') & fixtures.lineup_complete].set_index(KEYS).target.sort_index()
        self.assertEqual(len(expected),1066)
        pred = pd.read_csv(ROOT/'results/lineups/predictions.csv')
        for name in GROUPS:
            part = pred[pred.model==name].set_index(KEYS).sort_index()
            pd.testing.assert_series_equal(part.target,expected)
            np.testing.assert_allclose(part[CLASSES].sum(axis=1),1.)
