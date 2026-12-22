"""Correct v12 with earlier matches' shot volume relative to price-implied expectations."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import hashlib

import numpy as np
import pandas as pd
from import_market_odds import ALIASES, LEAGUES, SOURCE_ROOT, download, parse_csv
from import_market_teacher import EXTRA_ALIASES
from table_stakes import KEYS, MARKET, ROOT, evaluate

STATS = ["HS", "AS", "HST", "AST"]
FEATURES = [f"{stat}_{direction}_{half}" for half in (30, 120)
            for stat in ("shots", "on_target") for direction in ("diff","total")]


def fetch(pair):
    league, year = pair
    code = f"{year%100:02d}{(year+1)%100:02d}"
    url = f"{SOURCE_ROOT}/{code}/{LEAGUES[league]['code']}.csv"
    raw = download(url)
    frame = parse_csv(raw).dropna(subset=["FTHG","FTAG"]).copy()
    aliases = {**ALIASES[league], **EXTRA_ALIASES[league]}
    frame = frame.rename(columns={"HomeTeam":"home","AwayTeam":"away"})
    frame["date"] = pd.to_datetime(frame.Date,dayfirst=True,format="mixed").dt.strftime("%Y-%m-%d")
    frame["league"], frame["season"] = league, f"{year}-{year+1}"
    frame[["home","away"]] = frame[["home","away"]].replace(aliases)
    frame[STATS] = frame[STATS].apply(pd.to_numeric,errors="coerce")
    return frame[KEYS+STATS+["FTHG","FTAG"]], dict(url=url,sha256=hashlib.sha256(raw).hexdigest())


def make_features(frame):
    rows = []
    for _, league in frame.groupby("league"):
        past = defaultdict(lambda:deque(maxlen=32))
        gram = np.eye(3)*10
        moment = np.array([[12.,4.],[0.,0.],[0.,0.]])*10
        for day,batch in league.groupby("date",sort=True):
            date = pd.Timestamp(day)
            beta = np.linalg.solve(gram,moment)
            for r in batch.itertuples():
                values = []
                for half in (30,120):
                    ratings = []
                    for team in (r.home,r.away):
                        hist = past[team]
                        if hist:
                            w = np.array([2**(-(date-t).days/half) for t,_ in hist])
                            ratings.append(w @ np.stack([v for _,v in hist])/(2+w.sum()))
                        else:
                            ratings.append(np.zeros((2,2)).reshape(4))
                    h,a = ratings
                    for k in (0,1):
                        net = (h[k]-h[2+k])-(a[k]-a[2+k])
                        total = h[k]+h[2+k]+a[k]+a[2+k]
                        values.extend([net,total])
                rows.append({**{k:getattr(r,k) for k in KEYS},**dict(zip(FEATURES,values))})
            for r in batch.itertuples():
                p = np.array([getattr(r,k) for k in MARKET])
                y = np.array([[r.HS,r.HST],[r.AS,r.AST]])
                if not(np.isfinite(p).all() and (p>0).all() and np.isfinite(y).all()
                       and (y>=0).all() and (y[:,0]>=y[:,1]).all()):
                    continue
                strength = np.log(p[2]/p[0])
                x = np.array([[1.,strength,1.],[1.,-strength,-1.]])
                err = (y-x@beta)/[4,2]
                gram += x.T@x
                moment += x.T@y
                past[r.home].append((date,err.ravel()))
                past[r.away].append((date,err[::-1].ravel()))
    return pd.DataFrame(rows)


def historical_features():
    out = ROOT/"results/shot_surprise"
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(fetch,product(LEAGUES,range(2019,2025))))
    shots = pd.concat([frame for frame,_ in sources],ignore_index=True)
    games = pd.read_csv(ROOT/"data/enriched_matches.csv").merge(shots,on=KEYS,how="outer",
                                                               validate="1:1",indicator=True)
    if not (games._merge.eq("both").all() and games.home_goals.eq(games.FTHG).all()
            and games.away_goals.eq(games.FTAG).all() and len(games)==6396):
        raise ValueError("Shot archive does not match project fixtures and scores")
    history = pd.read_csv(ROOT/"data/market_state_history.csv")
    games = games.merge(history[KEYS+MARKET],on=KEYS,how="left",validate="1:1")
    pd.DataFrame([s for _,s in sources]).to_csv(out/"sources.csv",index=False)
    return make_features(games)


def main():
    evaluate(historical_features(),FEATURES,pd.read_csv(ROOT/'data/market_state_history.csv'),ROOT/'results/shot_surprise')


if __name__=="__main__":
    main()
