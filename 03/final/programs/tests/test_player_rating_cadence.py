import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Record

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from player_rating_cadence import cutoffs
from replacement_stints import reconstruct


class PlayerRatingCadenceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Record(game_id=1,home_club_id=10,away_club_id=20,home_goals=1,away_goals=0,league="epl")
        self.xi = {(1,10):tuple(range(100,111)),(1,20):tuple(range(200,211))}
        self.shots = (np.array([17.5,35.5,67.5]),np.array([.1,-.2,.3]),(1,0))

    def event(self, kind, minute, player, replacement=None, description=""):
        return Record(type=kind,minute=minute,club_id=10,player_id=player,
                      player_in_id=replacement,description=description)

    def test_substitutions_and_dismissals_split_same_match(self):
        goal = self.event("Goals",68,101)
        red = self.event("Cards",32,100,description="Second yellow")
        sub = self.event("Substitutions",61,102,155)
        rows,status = reconstruct(self.fixture,self.xi,[sub,red,goal],self.shots,
                                  separate=True,include_dismissals=True)
        self.assertEqual(status,"used")
        np.testing.assert_allclose([r[1]*90 for r in rows],[32,29,29])
        self.assertNotIn("player_100",rows[1][0])
        self.assertNotIn("player_102",rows[2][0])
        self.assertEqual(rows[2][0]["player_155"],1)
        self.assertEqual(rows[2][0]["manpower_epl"],-1)
        np.testing.assert_allclose(np.sum([r[2:] for r in rows],axis=0),[1,0,.4,.2])
        self.assertEqual(reconstruct(self.fixture,self.xi,[sub,red,goal],self.shots)[1],"dismissal")

    def test_bench_red_and_ambiguous_change(self):
        goal = self.event("Goals",68,101)
        red = self.event("Cards",32,155,description="Red card")
        rows,status = reconstruct(self.fixture,self.xi,[red,goal],self.shots,
                                  separate=True,include_dismissals=True)
        self.assertEqual(status,"used")
        self.assertTrue(all("manpower_epl" not in r[0] for r in rows))
        sub = self.event("Substitutions",32,102,155)
        self.assertEqual(reconstruct(self.fixture,self.xi,[red,sub,goal],self.shots,
                         separate=True,include_dismissals=True)[1],"ambiguous_dismissal_minute")

    def test_schedule_excludes_previous_day_observations(self):
        day = pd.Timestamp("2025-08-25")
        result = cutoffs(day,"2025-2026")
        self.assertEqual(result["B"],pd.Timestamp("2025-07-01"))
        self.assertEqual(result["C"],pd.Timestamp("2025-07-31"))
        self.assertEqual(result["D"],pd.Timestamp("2025-08-24"))
        self.assertEqual(result["E"],pd.Timestamp("2025-08-24"))
        self.assertEqual(result["E_no_red"],result["E"])


if __name__=="__main__":
    unittest.main()
