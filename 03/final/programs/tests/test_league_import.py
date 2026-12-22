import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from import_leagues import normalize_schedule
from transfer_experiment import target_data
from experiment import ROOT,FEATURES

class LeagueImportTests(unittest.TestCase):
    def test_completed_scores_and_exclusions(self):
        raw=pd.DataFrame({'date':['2020-01-01','2020-01-02','Date','2020-01-03'],'home':['a','b','Home','c'],'away':['b','a','Away','d'],'score':['2–1','0-0','Score',None]})
        result,audit=normalize_schedule(raw,'test','2019-2020')
        self.assertEqual(len(result),2)
        self.assertEqual(audit['excluded_rows'],2)
        self.assertEqual(list(result.home_goals),[2,0])
        with self.assertRaises(ValueError):normalize_schedule(pd.concat([raw.iloc[:1],raw.iloc[:1]]),'test','2019-2020')

    def test_other_league_results_cannot_change_features(self):
        import tempfile
        raw=pd.read_csv(ROOT/'data/league_matches.csv')
        before=target_data(ROOT/'data/league_matches.csv')['laliga']
        raw.loc[raw.league=='bundesliga','home_goals']=9
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'leagues.csv'
            raw.to_csv(path,index=False)
            after=target_data(path)['laliga']
        pd.testing.assert_frame_equal(before[FEATURES],after[FEATURES])

    def test_relegation_playoffs_are_not_league_games(self):
        raw=pd.DataFrame({'date':['2020-01-01','2020-01-02'],'home':['a','b'],'away':['b','c'],'score':['1–0','2–0'],'round':['Bundesliga','German 1/2 Relegation/Promotion play-offs']})
        result,audit=normalize_schedule(raw,'bundesliga','2019-2020')
        self.assertEqual(len(result),1)
        self.assertEqual(audit['excluded_completed_nonleague'],1)

if __name__=='__main__':unittest.main()
