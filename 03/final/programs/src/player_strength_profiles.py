"""Combine individual strength, action profiles and pre-match replacement scenarios."""
import numpy as np
import pandas as pd

from market_residual import interval
from replacement_stints import OUT as SOURCE, shifted
from table_stakes import CLASSES

OUT = SOURCE.parent / "player_strength_profiles"

# Verified identities in the 2023/24 Leverkusen event sample.
STATSBOMB_TO_TM = {
    3500:111455, 32712:484547, 30606:564545, 28268:401578, 40724:598577,
    10336:193082, 27133:644771, 8221:196357, 8804:7161, 33401:532776,
    7044:242086, 38004:659813, 41411:340322, 49337:483046, 9195:159088,
}


def profiles():
    players = pd.read_csv(SOURCE/"future_strength.csv")
    actions = pd.read_csv(SOURCE/"action_players.csv").rename(columns={"pid":"statsbomb_id"})
    actions["player_id"] = actions.statsbomb_id.map(STATSBOMB_TO_TM)
    assert actions.player_id.notna().all() and actions.player_id.isin(players.player_id).all()
    actions["action_minutes"] = actions.minutes_early + actions.minutes_late
    for field in ["xt90","vaep90"]:
        actions[field] = (actions[field+"_early"]*actions.minutes_early +
                          actions[field+"_late"]*actions.minutes_late)/actions.action_minutes
    actions["action_season"] = "2023-2024"
    fields = ["player_id","statsbomb_id","action_season","action_minutes","xt90","vaep90"]
    return players.merge(actions[fields],on="player_id",how="left",validate="1:1")


def main():
    OUT.mkdir(exist_ok=True)
    profiles().to_csv(OUT/"profiles.csv",index=False)
    weights = pd.read_csv(SOURCE/"strength_calibration.csv",parse_dates=["valid_from"])
    pairs = pd.read_csv(SOURCE/"pairs.csv",parse_dates=["date"])
    pairs = pd.merge_asof(pairs.sort_values("date"), weights.sort_values("valid_from"),
                          left_on="date", right_on="valid_from")
    assert pairs.valid_from.notna().all() and (pairs.valid_from < pairs.date).all()
    pairs["absent_strength"] = pairs.goal_old*pairs.goal_weight + pairs.xg_old*pairs.xg_weight
    pairs["replacement_strength"] = pairs.goal_new*pairs.goal_weight + pairs.xg_new*pairs.xg_weight
    pairs["team_loss"] = (pairs.absent_strength-pairs.replacement_strength)*pairs.minutes/90
    pairs.to_csv(OUT/"replacement_values.csv",index=False)

    games = pd.read_csv(SOURCE/"predictions.csv",parse_dates=["date"])
    losses = pairs.groupby(["date","team"]).team_loss.sum()
    matched_keys = set()
    for side in ["home","away"]:
        keys = pd.MultiIndex.from_frame(games[["date",side]])
        assert keys.is_unique
        matched_keys.update(set(keys) & set(losses.index))
        games[side+"_loss"] = losses.reindex(keys).to_numpy()
    assert matched_keys == set(losses.index)
    assert (games[["home_loss","away_loss"]].notna().any(axis=1)==games.news).all()
    diff = games.away_loss.fillna(0)-games.home_loss.fillna(0)
    base = games[["base_"+c for c in CLASSES]].to_numpy()
    adjusted = np.array([shifted(p,d) if d else p for p,d in zip(base,diff)])
    assert np.all(adjusted>0) and np.allclose(adjusted.sum(axis=1),1)
    games[["strength_"+c for c in CLASSES]] = adjusted
    cols = ["date","home","away","news","outcome","home_loss","away_loss"]
    cols += [k+"_"+c for k in ["base","strength","v12","market","net"] for c in CLASSES]
    games[cols].to_csv(OUT/"forecasts.csv",index=False)
    rows = []
    for scope,g in [("archive",games),("news",games[games.news])]:
        idx = np.arange(len(g)),g.outcome.to_numpy()
        def loss(k):
            return -np.log(g[[k+"_"+c for c in CLASSES]].to_numpy()[idx])
        for method in ["base","strength","v12","market","net"]:
            scores = loss(method)
            delta = scores-loss("base")
            lo,hi = interval(delta,g.date.dt.to_period("W-SUN").astype(str).to_numpy())
            rows.append(dict(scope=scope,method=method,n=len(g),log_loss=scores.mean(),
                             delta=delta.mean(),low=lo,high=hi))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"metrics.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
