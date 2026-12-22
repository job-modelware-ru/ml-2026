"""European results relative to Elo and midweek workload of domestic regulars."""
from collections import Counter, defaultdict, deque
import json

import numpy as np
import pandas as pd

from import_lineups import CACHE, COMPETITIONS, KEYS, ROOT, align_games, digest, reference
from table_stakes import BASE, CLASSES, MARKET, evaluate
from market_residual import interval

FORM = ["form_diff","form_sum"]
LOAD = ["core_diff","core_sum","recent_diff","recent_sum"]


def load_data():
    manifest = json.loads((ROOT/"data/lineup_manifest.json").read_text())
    for name in ("games.csv.gz","appearances.csv.gz"):
        if digest(CACHE/name)!=manifest["sources"][name]["sha256"]:
            raise ValueError(f"Unexpected source revision: {name}")
    games = pd.read_csv(CACHE/"games.csv.gz")
    fixtures,_ = align_games(games,reference(CACHE))
    fixtures = fixtures[fixtures.season<="2024-2025"].set_index("game_id")
    games.date = games.game_id.map(fixtures.date).fillna(games.date)
    games = games[(games.date<=fixtures.date.max()) & (games.competition_type.eq("domestic_league")
                  | games.competition_id.isin(["CL","CLQ"]))].copy()
    relevant = games[games.competition_id.isin([*COMPETITIONS,"CL","CLQ"])]
    columns = ["game_id","player_club_id","player_id","minutes_played"]
    chunks = [c[c.game_id.isin(relevant.game_id)] for c in pd.read_csv(
        CACHE/"appearances.csv.gz",usecols=columns,chunksize=200000)]
    apps = pd.concat(chunks).dropna(subset=["minutes_played"])
    if apps.duplicated(["game_id","player_id"]).any():
        raise ValueError("Duplicate appearance")
    apps = apps[apps.minutes_played.between(0,130)]
    minutes = {(g,t):dict(zip(f.player_id,f.minutes_played)) for (g,t),f in
               apps.groupby(["game_id","player_club_id"],sort=False) if len(f)>=11}
    return games,fixtures,minutes


def build(games, fixtures, minutes):
    target_clubs = set(fixtures.home_club_id) | set(fixtures.away_club_id)
    rating = defaultdict(lambda:1500.)
    regular = defaultdict(lambda:deque(maxlen=8))
    europe = defaultdict(lambda:deque(maxlen=32))
    rows = []
    audit = Counter()
    for day,batch in games.groupby("date",sort=True):
        today = pd.Timestamp(day)
        for r in batch[batch.game_id.isin(fixtures.index)].itertuples():
            teams = []
            recent = False
            for club in [r.home_club_id,r.away_club_id]:
                form,load,exposure = 0.,0.,0.
                for date,residual,core in europe[club]:
                    days = (today-date).days
                    form += 2**(-days/45)*residual
                    if days<=7:
                        recent = True
                        recovery = 2**(-(days-1)/3)
                        exposure += recovery
                        if core is not None:
                            load += recovery*core
                teams.append(np.array([form,load,exposure]))
            h,a = teams
            values = np.column_stack([h-a,h+a]).ravel()
            rows.append({**fixtures.loc[r.game_id,KEYS].to_dict(),**dict(zip(FORM+LOAD,values)),
                         "recent_europe":recent})
        updates = Counter()
        for r in batch.itertuples():
            h,a = r.home_club_id,r.away_club_id
            margin = r.home_club_goals-r.away_club_goals
            if pd.isna(margin):
                continue
            expected = 1/(1+10**(-(rating[h]-rating[a]+65)/400))
            residual = (1 if margin>0 else .5 if margin==0 else 0)-expected
            updates[h] += 28*residual
            updates[a] -= 28*residual
            for club,sign in [(h,1),(a,-1)]:
                played = minutes.get((r.game_id,club))
                if r.competition_id in ("CL","CLQ"):
                    totals = Counter()
                    for previous in regular[club]:
                        totals.update(previous)
                    core = None
                    if len(regular[club])>=3 and played is not None:
                        starters = [pid for pid,_ in totals.most_common(11)]
                        core = sum(played.get(pid,0) for pid in starters)/990
                    europe[club].append((today,sign*residual,core))
                    if club in target_clubs:
                        audit["europe_team_games"] += 1
                        audit["with_core_minutes"] += int(core is not None)
                elif r.competition_id in COMPETITIONS:
                    regular[club].append(played or {})
        for club,value in updates.items():
            rating[club] += value
    return pd.DataFrame(rows),dict(audit)


def main():
    games,fixtures,minutes = load_data()
    features,audit = build(games,fixtures,minutes)
    history = pd.read_csv(ROOT/"data/market_state_history.csv")
    root = ROOT/"results/european_minutes"
    for name,cols in [("full",FORM+LOAD),("form",FORM),("workload",LOAD)]:
        out = root/name
        out.mkdir(exist_ok=True,parents=True)
        evaluate(features,cols,history,out)
    pred = pd.read_csv(root/"full/predictions.csv")
    if len(pred)!=3198 or pred.duplicated(KEYS).any():
        raise ValueError("Incomplete evaluation")
    np.testing.assert_allclose(pred[CLASSES].sum(axis=1),1)
    recent = pred.loc[pred.recent_europe]
    idx = np.arange(len(recent)),recent.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
    loss = -np.log(recent[CLASSES].to_numpy()[idx])
    weeks = pd.to_datetime(recent.date).dt.to_period("W-SUN").astype(str).to_numpy()
    metrics = []
    for name,cols in [("v12",BASE),("market",MARKET)]:
        ref = -np.log(recent[cols].to_numpy()[idx])
        delta = loss-ref
        low,high = interval(delta,weeks)
        metrics.append(dict(ref=name,n=len(recent),model=loss.mean(),reference=ref.mean(),
                            delta=delta.mean(),low=low,high=high))
    pd.DataFrame(metrics).to_csv(root/"recent_europe.csv",index=False)
    (root/"coverage.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()


