"""Infer previous-match scoring rates from quarter handicaps and totals."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaincinv
from scipy.stats import skellam

from external_rating import forecast
from import_market_odds import ALIASES, LEAGUES, SOURCE_ROOT, download, parse_csv
from import_market_teacher import EXTRA_ALIASES
from market_residual import interval
from table_stakes import BASE, CLASSES, KEYS, MARKET, ROOT

AH = ["AHCh","AvgCAHH","AvgCAHA","AvgC>2.5","AvgC<2.5"]
ODDS = ["AvgC"+c for c in CLASSES]


def fetch(pair):
    league,year = pair
    code = f"{year%100:02d}{(year+1)%100:02d}"
    url = f"{SOURCE_ROOT}/{code}/{LEAGUES[league]['code']}.csv"
    raw = download(url)
    frame = parse_csv(raw).dropna(subset=["FTHG","FTAG"]).copy()
    aliases = {**ALIASES[league],**EXTRA_ALIASES[league]}
    frame = frame.rename(columns={"HomeTeam":"home","AwayTeam":"away"})
    frame["date"] = pd.to_datetime(frame.Date,dayfirst=True,format="mixed").dt.strftime("%Y-%m-%d")
    frame["league"],frame["season"] = league,f"{year}-{year+1}"
    frame[["home","away"]] = frame[["home","away"]].replace(aliases)
    frame[AH+ODDS] = frame[AH+ODDS].apply(pd.to_numeric,errors="coerce")
    return frame[KEYS+AH+ODDS+["FTHG","FTAG"]],dict(url=url,sha256=hashlib.sha256(raw).hexdigest())


def settled_share(line, home, away):
    # Split the stake between the nearest half-goal lines (identical for whole/half).
    wins = losses = 0.
    for leg in (np.floor(2*line)/2,np.ceil(2*line)/2):
        wins += skellam.sf(np.floor(-leg),home,away)
        losses += skellam.cdf(np.ceil(-leg)-1,home,away)
    return wins/(wins+losses)


def implied(frame):
    line,ho,ao,over,under = frame[AH].to_numpy().T
    valid = np.isfinite(frame[AH]).all(axis=1) & (frame[AH[1:]]>1).all(axis=1)
    valid &= np.isclose(4*line,np.round(4*line))
    line,ho,ao,over,under = (v[valid] for v in (line,ho,ao,over,under))
    total = gammaincinv(3,under/(over+under))
    target = ao/(ao+ho)
    lo,hi = total*1e-6,total*(1-1e-6)
    for _ in range(32):
        mid = (lo+hi)/2
        below = settled_share(line,mid,total-mid)<target
        lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
    h = (lo+hi)/2
    a = total-h
    p = np.column_stack([skellam.cdf(-1,h,a),skellam.pmf(0,h,a),skellam.sf(0,h,a)])
    error = abs(settled_share(line,h,a)-target)
    p[error>1e-7] = np.nan
    result = np.full((len(frame),3),np.nan)
    result[valid] = p
    return result


def main():
    out = ROOT/"results/handicap_rating"
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(fetch,product(LEAGUES,range(2019,2025))))
    games = pd.concat([f for f,_ in sources],ignore_index=True)
    ref = pd.read_csv(ROOT/"data/enriched_matches.csv")
    games = ref.merge(games,on=KEYS,how="outer",validate="1:1")
    if len(games)!=6396 or not (games.FTHG.eq(games.home_goals)&games.FTAG.eq(games.away_goals)).all():
        raise ValueError("Invalid fixture alignment")
    pd.DataFrame([s for _,s in sources]).to_csv(out/"sources.csv",index=False)
    source = ROOT/"results/transfer_shock"
    warm = pd.read_csv(source/"validation_predictions.csv").query("season == '2021-2022'")
    history = pd.read_csv(ROOT/"data/market_state_history.csv")
    warm = warm.merge(history[KEYS+MARKET],on=KEYS,validate="1:1")
    archive = pd.concat([warm,pd.read_csv(source/"predictions.csv")],ignore_index=True)
    games["HomeTeam"],games["AwayTeam"] = games.home,games.away
    prices = games[ODDS].where((games[ODDS]>1).all(axis=1),axis=0).to_numpy()
    q = 1/prices
    q /= q.sum(axis=1,keepdims=True)
    primary = implied(games)
    matched = np.isfinite(q).all(axis=1)&np.isfinite(primary).all(axis=1)
    metrics,settings,parts = [],[],[]
    for name,p in [("handicap",primary),("control_1x2",q),("handicap_outcomes",primary)]:
        games[["closing"+c for c in CLASSES]] = np.where(matched[:,None],p,np.nan)
        dated = games.assign(date=pd.to_datetime(games.date))
        ratings = pd.concat([forecast(g,.05,.18) for _,g in dated.groupby("league")])
        data = archive.merge(games[KEYS].join(ratings),on=KEYS,validate="1:1")
        for season in sorted(data.season.unique())[1:]:
            train = data[data.season<season]
            batch = data[data.season==season].copy()
            if train.date.max()>=batch.date.min() or len(batch)!=1066:
                raise ValueError("Invalid split")
            def blend(frame,w):
                return (1-w)*frame[BASE].to_numpy()+w*frame[CLASSES].to_numpy()
            def objective(w):
                if name == 'handicap_outcomes':
                    labels = train.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
                    return -np.log(blend(train,w)[np.arange(len(train)),labels]).mean()
                return -(train[MARKET].to_numpy()*np.log(blend(train,w))).sum(axis=1).mean()
            best = minimize_scalar(objective,bounds=(0,1),method="bounded")
            w = min([0.,best.x,1.],key=objective)
            batch[CLASSES] = blend(batch,w)
            settings.append(dict(model=name,season=season,weight=w,n_train=len(train),last_train=train.date.max()))
            batch["model"] = name
            parts.append(batch[KEYS+BASE+MARKET+CLASSES+["model","target"]])
        test = pd.concat([b for b in parts if b.model.iloc[0]==name])
        for group,g in [("all",test),*test.groupby("season")]:
            idx = np.arange(len(g)),g.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
            loss = -np.log(g[CLASSES].to_numpy()[idx])
            for label,cols in [("v12",BASE),("market",MARKET)]:
                reference = -np.log(g[cols].to_numpy()[idx])
                gap = loss-reference
                low,high = interval(gap,pd.to_datetime(g.date).dt.to_period("W-SUN").astype(str).to_numpy())
                metrics.append(dict(model=name,group=group,ref=label,n=len(g),loss=loss.mean(),
                                    gap=gap.mean(),low=low,high=high))
    pd.concat(parts).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(settings).to_csv(out/"weights.csv",index=False)
    results = pd.DataFrame(metrics)
    results.to_csv(out/"metrics.csv",index=False)
    print("usable paired observations",matched.sum(),"/",len(games))
    print(results.to_string(index=False))


if __name__=="__main__":
    main()

