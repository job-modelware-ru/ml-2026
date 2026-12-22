"""Evaluate saved pilot player projections against observed minutes and starting XIs."""
import pandas as pd
from player_market import load_rosters
from import_lineups import ROOT


def main():
    teams,starters = load_rosters()
    actual = set()
    for r in teams.itertuples():
        for team,club in [(r.home,r.home_club_id),(r.away,r.away_club_id)]:
            actual.update((str(r.date.date()),team,p) for p in starters.get((r.game_id,club),()))
    rows = []
    for folder in ["dated_squad","learned_squad"]:
        g = pd.read_csv(ROOT/"results"/folder/"players.csv")
        starts = [(r.date,r.team,r.player_id) in actual for r in g.itertuples()]
        rows.append(dict(method=folder,n=len(g),minute_mae=(g.minutes-g.actual_minutes).abs().mean(),
                         start_brier=((g.start-starts)**2).mean(),
                         appearance_brier=((g.appearance-g.actual_minutes.gt(0))**2).mean()))
    scores = pd.DataFrame(rows)
    scores.to_csv(ROOT/"results/learned_squad/player_metrics.csv",index=False)
    print(scores.to_string(index=False))


if __name__=="__main__":
    main()
