"""Normalize each bookmaker first; select teacher and target share on past outcomes."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from import_market_odds import ALIASES, LEAGUES, SOURCE_ROOT, download, parse_csv
from import_market_teacher import EXTRA_ALIASES
from joint_feature_pooled import feature_history,train,OUT,KEYS,CLASSES,BASE,MARKET
from fusion_targets import loss
from market_residual import interval

DEST = OUT.parent/"market_teacher_grid"
BOOKS = ["B365","BW","IW","PS","WH","VC"]
WEIGHTS = [100,95,90,85,75,50]
CONS = ["consensus_"+c for c in CLASSES]


def normalize(frame,book):
    odds = frame.reindex(columns=[book+c for c in CLASSES]).apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float,copy=True)
    odds[~(np.isfinite(odds)&(odds>1)).all(axis=1)] = np.nan
    q = 1/odds
    return q/q.sum(axis=1,keepdims=True)


def fetch(pair):
    league,year = pair
    code = f"{year%100:02d}{(year+1)%100:02d}"
    url = f"{SOURCE_ROOT}/{code}/{LEAGUES[league]['code']}.csv"
    content = download(url)
    raw = parse_csv(content).dropna(subset=["FTHG","FTAG"]).copy()
    aliases = {**ALIASES[league],**EXTRA_ALIASES[league]}
    f = pd.DataFrame(dict(league=league,season=f"{year}-{year+1}",
                          date=pd.to_datetime(raw.Date,format="mixed",dayfirst=True),
                          home=raw.HomeTeam.replace(aliases),away=raw.AwayTeam.replace(aliases)))
    quotes = np.stack([normalize(raw,b) for b in BOOKS],axis=1)
    n = np.isfinite(quotes[:,:,0]).sum(axis=1)
    consensus = np.nansum(quotes,axis=1)/np.maximum(n,1)[:,None]
    consensus[n<2] = np.nan
    f[CONS] = consensus
    f["n_books"] = n
    for i,c in enumerate(CLASSES):
        f["check_"+c] = quotes[:,0,i]
    audit = dict(url=url,sha256=hashlib.sha256(content).hexdigest(),fixtures=len(f),min_books=n.min(),
                 **{b:int(np.isfinite(quotes[:,i,0]).sum()) for i,b in enumerate(BOOKS)})
    return f,audit


def run(data,features):
    DEST.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(fetch,product(LEAGUES,range(2019,2025))))
    archive = pd.concat([f for f,_ in sources],ignore_index=True)
    pd.DataFrame([a for _,a in sources]).to_csv(DEST/"sources.csv",index=False)
    data = data.merge(archive,on=KEYS,how="outer",validate="1:1",indicator=True)
    if len(data)!=6396 or not data._merge.eq("both").all() or set(features)&set(MARKET+CONS):
        raise ValueError("Teacher alignment error")
    np.testing.assert_allclose(data[MARKET],data[["check_"+c for c in CLASSES]],atol=1e-10,equal_nan=True)
    data[KEYS+CONS+["n_books"]].to_csv(DEST/"consensus.csv",index=False)
    teachers = {"bet365":MARKET,"consensus":CONS}
    settings = list(product(teachers,WEIGHTS))
    last_scores,parts,folds = {},[],[]
    for season in sorted(data.season.unique())[-4:]:
        past = data[(data.season<season)&data[MARKET+CONS].notna().all(axis=1)]
        test = data[data.season==season]
        if len(test)!=1066 or past.date.max()>=test.date.min():
            raise ValueError("Overlapping folds")
        picks = {}
        if last_scores:
            for teacher in teachers:
                picks["selected_"+teacher] = min((s for s in settings if s[0]==teacher),key=last_scores.get)
            picks["selected"] = min(settings,key=last_scores.get)
        forecasts,scores = {},{}
        part = test[KEYS+MARKET+["home_goals","away_goals"]].copy()
        fields = {}
        for teacher,w in settings:
            setting = teacher,w
            p = train(past,test,features,market_weight=w/100,teacher_columns=teachers[teacher])
            forecasts[setting] = p
            scores[setting] = loss(test,p).mean()
            folds.append(dict(season=season,teacher=teacher,weight=w,n_train=len(past),
                              train_end=past.date.max(),n_forecasts=len(test),log_loss=scores[setting],
                              previous_validation_loss=last_scores.get(setting,np.nan),chosen=picks.get("selected")==setting))
            for j,c in enumerate(CLASSES):
                fields[f"{teacher}_{w}_{c}"] = p[:,j]
        for rule,setting in picks.items():
            for j,c in enumerate(CLASSES):
                fields[rule+"_"+c] = forecasts[setting][:,j]
        if picks:
            parts.append(part.assign(**fields))
        last_scores = scores
    f = pd.concat(parts)
    ref = pd.read_csv(OUT/"pooled_predictions.csv",parse_dates=["date"])
    f = f.merge(ref[KEYS+BASE+CLASSES],on=KEYS,validate="1:1")
    if len(f)!=3198:
        raise ValueError("Incomplete test population")
    f.to_csv(DEST/"predictions.csv",index=False)
    pd.DataFrame(folds).to_csv(DEST/"folds.csv",index=False)
    previous = loss(f,f[CLASSES].to_numpy())
    weeks = f.date.dt.to_period("W-SUN").astype(str).to_numpy()
    rows = []
    models = [f"{t}_{w}" for t,w in settings]+["selected_bet365","selected_consensus","selected"]
    for name in models+["previous_115","v12","early_market_p"]:
        cols = CLASSES if name=="previous_115" else BASE if name=="v12" else [name+"_"+c for c in CLASSES]
        l = loss(f,f[cols].to_numpy())
        d = l-previous
        lo,hi = interval(d,weeks)
        rows.append(dict(model=name,n=len(f),log_loss=l.mean(),delta=d.mean(),low=lo,high=hi))
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST/"metrics.csv",index=False)
    print(summary.to_string(index=False))
    print("Paired teacher coverage",data[MARKET+CONS].notna().all(axis=1).sum())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(*feature_history())
