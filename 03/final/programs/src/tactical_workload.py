"""Correct v12 using workload, coaching tenure and formations from earlier fixtures."""
from collections import defaultdict, deque
import json
import numpy as np
import pandas as pd
from import_lineups import CACHE, KEYS, ROOT, align_games, digest, reference
from table_stakes import evaluate


def historical_features():
    source = CACHE/"games.csv.gz"
    manifest = json.loads((ROOT/"data/lineup_manifest.json").read_text())
    if digest(source) != manifest["sources"][source.name]["sha256"]:
        raise ValueError("Source checksum mismatch")
    raw = pd.read_csv(source)
    fixtures,_ = align_games(raw,reference(CACHE))
    fixtures = fixtures[fixtures.season<="2024-2025"].set_index("game_id")
    raw.date = raw.game_id.map(fixtures.date).fillna(raw.date)
    raw = raw[raw.competition_type.isin(["domestic_league","domestic_cup","international_cup",
                                          "other"]) & (raw.date<=fixtures.date.max())]
    history = defaultdict(lambda:deque(maxlen=32))
    rows = []
    for day,batch in raw.groupby("date",sort=True):
        today = pd.Timestamp(day)
        for r in batch[batch.game_id.isin(fixtures.index)].itertuples():
            vector = []
            for team in [r.home_club_id,r.away_club_id]:
                prev = list(history[team])
                last = prev[-1] if prev else (None,None,None)
                days = [(today-p[0]).days for p in prev]
                boss = last[1]
                tenure = 0
                for _,name,_ in reversed(prev):
                    if name != boss or pd.isna(name):
                        break
                    tenure += 1
                formations = [p[2] for p in prev[-6:] if pd.notna(p[2])]
                stable = formations.count(formations[-1])/len(formations) if formations else 0
                vector.append(np.array([1/(1+tenure), stable, sum(d<=8 for d in days)/3,
                                        sum(d<=21 for d in days)/6, min(days[-1],21)/21 if days else 1]))
            values = np.r_[vector[0]-vector[1],(vector[0]+vector[1])/2]
            rows.append({**fixtures.loc[r.game_id,KEYS].to_dict(),**dict(zip(range(10),values))})
        for r in batch.itertuples():
            for side in ["home","away"]:
                team = getattr(r,side+"_club_id")
                history[team].append((today,getattr(r,side+"_club_manager_name"),getattr(r,side+"_club_formation")))
    features = pd.DataFrame(rows)
    names = [f"{kind}_{feature}" for kind in ["diff","mean"] for feature in
             ["new_manager","formation_stability","games_8d","games_21d","rest"]]
    features = features.rename(columns=dict(enumerate(names)))
    return features


def main():
    features = historical_features()
    names = [c for c in features if c not in KEYS]
    out = ROOT/"results/tactical_workload"
    out.mkdir(exist_ok=True)
    evaluate(features,names,pd.read_csv(ROOT/"data/market_state_history.csv"),out)


if __name__=="__main__":
    main()
