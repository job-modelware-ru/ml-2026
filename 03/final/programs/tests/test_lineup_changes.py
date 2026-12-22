import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from audit_lineup_market_snapshots import HASHES, audit
from lineup_change_experiment import CHANGE, GROUPS, KEYS, ROOT, build_changes, typical


class LineupChangeTests(unittest.TestCase):
    def test_usual_xi_requires_history_and_prefers_more_recent_ties(self):
        common = list(range(10))
        self.assertIsNone(typical([common+[12],None,common+[13]]))
        self.assertEqual(typical([common+[12],common+[13],common+[14]]),common+[14])

    def test_current_player_stats_do_not_change_current_lineup_delta(self):
        dates = pd.date_range('2025-01-01',periods=5)
        frame = pd.DataFrame([dict(game_id=i,date=d,league='epl',season='2024-2025',
                                   home='A',away='B',home_club_id=1,away_club_id=2,home_goals=1,away_goals=0)
                              for i,d in enumerate(dates)])
        starters = {(i,1): list(range(1,12)) if i<3 else list(range(2,13)) for i in range(5)}
        starters.update({(i,2):list(range(21,32)) for i in range(5)})
        elo = dict.fromkeys(range(5),0.)
        history = {0:[(1,90,3)]}
        first = build_changes(frame,starters,history,elo)
        second = build_changes(frame,starters,{**history,3:[(12,90,8)]},elo)
        pd.testing.assert_frame_equal(first.loc[:3,CHANGE],second.loc[:3,CHANGE])
        self.assertEqual(first.loc[3,'home_changed_players'],1)
        self.assertLess(first.loc[3,'home_production_change'],0.)
        self.assertGreater(second.loc[4,'home_production_change'],first.loc[4,'home_production_change'])

    def test_temporal_comparison_uses_same_fixtures(self):
        out = ROOT/'results/lineup_changes'
        pred = pd.read_csv(out/'predictions.csv')
        split = pd.read_csv(out/'splits.csv')
        self.assertTrue((split.train_end<split.test_start).all())
        self.assertFalse(pred.duplicated(KEYS+['model']).any())
        base = pred[pred.model=='dynamic'].set_index(KEYS).target.sort_index()
        self.assertEqual(len(base),3198)
        for model in GROUPS:
            f = pred[pred.model==model].set_index(KEYS).sort_index()
            pd.testing.assert_series_equal(f.target,base)
            np.testing.assert_allclose(f[['A','D','H']].sum(axis=1),1.)


class SnapshotAuditTests(unittest.TestCase):
    def test_rejects_early_late_stale_and_unconfirmed_records(self):
        base = dict(fixture_id='valid',league='epl',home='A',away='B',market_source='Book',
                    lineup_source='Official',both_xis_confirmed=True,kickoff='2026-12-01T20:00:00Z',
                    home_lineup_seen_at='2026-12-01T18:46:00Z',away_lineup_seen_at='2026-12-01T18:47:00Z',
                    quote_at='2026-12-01T19:23:00Z',quote_seen_at='2026-12-01T19:24:00Z',
                    forecast_saved_at='2026-12-01T19:28:00Z',odds_A=3.,odds_D=4.,odds_H=2.,
                    forecast_A=.3,forecast_D=.2,forecast_H=.5,**dict.fromkeys(HASHES,'a'*64))
        cases = [base,
                 {**base,'fixture_id':'early','quote_at':'2026-12-01T18:45:00Z'},
                 {**base,'fixture_id':'stale','quote_at':'2026-12-01T19:10:00Z'},
                 {**base,'fixture_id':'late','forecast_saved_at':'2026-12-01T19:31:00Z'},
                 {**base,'fixture_id':'predicted','both_xis_confirmed':False},
                 {**base,'fixture_id':'date','kickoff':'2026-12-01'}]
        out = audit(pd.DataFrame(cases)).set_index('fixture_id')
        self.assertEqual(out.audit_status.tolist(),['eligible']+['rejected']*5)
        self.assertIn('quote_before_confirmed_lineups',out.loc['early','audit_reasons'])
        self.assertIn('stale_or_future_quote',out.loc['stale','audit_reasons'])
        self.assertIn('forecast_not_saved_in_window',out.loc['late','audit_reasons'])
        self.assertIn('lineups_unconfirmed',out.loc['predicted','audit_reasons'])
        self.assertIn('invalid_kickoff',out.loc['date','audit_reasons'])
        self.assertAlmostEqual(out.loc['valid',['market_A','market_D','market_H']].sum(),1.)
