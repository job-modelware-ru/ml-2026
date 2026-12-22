"""Measure starter identification and outcome loss conditional on lineup surprises."""
from whole_lineup import OUT,CLASSES,BASE,interval
import numpy as np
import pandas as pd


def main():
    matches = pd.read_csv(OUT/"predictions.csv",parse_dates=["date"])
    p = pd.read_csv(OUT/"player_probabilities.csv.gz")
    top = p.sort_values(["game_id","club_id","start_probability","player_id"],
                        ascending=[True,True,False,True]).groupby(["game_id","club_id"]).head(11)
    hit = top.groupby(["game_id","club_id"]).started.sum().rename("correct_starters").reset_index()
    games = matches[matches.complete_xi & matches.sampled_sides.eq(2)].copy()
    hit = hit[hit.game_id.isin(games.game_id)]
    if len(hit)!=2*len(games):
        raise ValueError("Incomplete side coverage")
    hit.to_csv(OUT/"starter_accuracy.csv",index=False)
    games["min_correct"] = games.game_id.map(hit.groupby("game_id").correct_starters.min())
    summary = []
    for label,g in [("all_covered",games),("three_or_more_misses_one_side",games[games.min_correct<=8]),
                    ("at_most_two_misses_both",games[games.min_correct>8])]:
        idx = np.arange(len(g)),g.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
        def loss(cols):
            return -np.log(g[cols].to_numpy()[idx])
        actual = loss(["known_"+c for c in CLASSES])
        expected = loss(["expected_"+c for c in CLASSES])
        lo,hi = interval(actual-expected,g.date.dt.to_period("W-SUN").astype(str).to_numpy())
        summary.append(dict(group=label,n=len(g),baseline=loss(BASE).mean(),expected=expected.mean(),
                            known=actual.mean(),delta=(actual-expected).mean(),low=lo,high=hi))
    print("Mean correct XI",hit.correct_starters.mean())
    df = pd.DataFrame(summary)
    df.to_csv(OUT/"lineup_surprise.csv",index=False)
    print(df.to_string(index=False))


if __name__=="__main__":
    main()
