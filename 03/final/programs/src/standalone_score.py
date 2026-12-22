"""Standalone joint score model trained on dated club states, with a saved forecast CLI."""
import argparse
from collections import defaultdict
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from threadpoolctl import threadpool_limits

from import_division_market import COUNTRIES, normalize
from import_market_odds import SOURCE_ROOT, download, parse_csv
from table_stakes import BASE, CLASSES, KEYS, MARKET, ROOT
from market_residual import interval

OUT = ROOT/"results/standalone_score"
CLUB = ["price_strength","price_draw","goal_attack","goal_defence"]
GRID = np.arange(13)
H,A = [m.ravel() for m in np.meshgrid(GRID,GRID,indexing="ij")]
STATS = np.column_stack([H,A,H==A,(H==0)&(A==0),(H==1)&(A==1),
                         (H>=3)&(A>=3),(H+A)>=5]).astype(float)
OFFSET = -gammaln(H+1)-gammaln(A+1)
LABEL = np.where(H>A,2,np.where(H==A,1,0))
FEATURES = ["constant","germany","spain","second","strength","draw",
            "home_attack","home_defence","away_attack","away_defence","home_rest","away_rest"]


def load_data():
    old = pd.read_csv(ROOT/"data/division_market_matches.csv")
    early = pd.read_csv(ROOT/"data/market_state_history.csv")[KEYS+MARKET]
    parts = [old.merge(early,on=KEYS,how="left",validate="1:1")]
    manifests = []
    for league,(top,second,_,_) in COUNTRIES.items():
        for div,code in enumerate([top,second],1):
            url = f"{SOURCE_ROOT}/2526/{code}.csv"
            content = download(url)
            raw = parse_csv(content)
            season = "2025-2026"
            f,audit,_ = normalize(raw,league,season,div,code)
            odds = raw[["B365"+c for c in CLASSES]].apply(pd.to_numeric,errors="coerce").to_numpy()
            odds = odds[f.index.to_numpy(dtype=int)]
            odds[~(np.isfinite(odds)&(odds>1)).all(axis=1)] = np.nan
            q = 1/odds
            f[MARKET] = q/q.sum(axis=1,keepdims=True)
            parts.append(f)
            manifests.append(dict(url=url,sha256=hashlib.sha256(content).hexdigest(),**audit))
    data = pd.concat(parts,ignore_index=True)
    data.date = pd.to_datetime(data.date,format="mixed")
    if data.duplicated(KEYS).any() or data[["home_goals","away_goals"]].isna().any().any():
        raise ValueError("Invalid archive")
    pd.DataFrame(manifests).to_csv(OUT/"sources_2526.csv",index=False)
    return data.sort_values("date")


def get_state(states,key,day,division):
    if key not in states:
        return np.array([-.65 if division==2 else 0.,0.,0.,0.]),21
    last,values = states[key]
    days = (day-last).days
    if days<0:
        raise ValueError("Reversed dates")
    return values*2**(-days/540),min(days,21)


def inputs(league,division,h,a,rh,ra):
    return [1,league=="bundesliga",league=="laliga",division==2,h[0]-a[0],h[1]+a[1],
            h[2],h[3],a[2],a[3],np.log1p(rh)-2,np.log1p(ra)-2]


def build(data):
    states = {}
    rows = []
    for day,batch in data.groupby("date",sort=True):
        updates = {}
        for r in batch.itertuples():
            hk,ak = (r.league,r.home),(r.league,r.away)
            h,rh = get_state(states,hk,day,r.division)
            a,ra = get_state(states,ak,day,r.division)
            rows.append(dict(zip(FEATURES,inputs(r.league,r.division,h,a,rh,ra))) |
                        {k:getattr(r,k) for k in KEYS})
            p = np.array([r.source_p_A,r.source_p_D,r.source_p_H])
            if np.isfinite(p).all() and (p>0).all():
                strength = np.log(p[2]/p[0])-(.42+h[0]-a[0])
                draw = np.log(p[1]/np.sqrt(p[0]*p[2]))-(-.28+h[1]+a[1])
                h[:2] += [.22*strength,.12*draw]
                a[:2] += [-.22*strength,.12*draw]
            home_err = np.clip(r.home_goals-np.exp(np.clip(.4+h[2]+a[3],-2,2)),-4,4)
            away_err = np.clip(r.away_goals-np.exp(np.clip(.16+a[2]+h[3],-2,2)),-4,4)
            h[2:] += .045*np.array([home_err,away_err])
            a[2:] += .045*np.array([away_err,home_err])
            if hk in updates or ak in updates:
                raise ValueError("Duplicate team on a match day")
            updates[hk],updates[ak] = (day,h),(day,a)
        states.update(updates)
    return data.merge(pd.DataFrame(rows),on=KEYS,validate="1:1"),states


def design(frame):
    return frame[FEATURES].to_numpy(dtype=float)


def fit(frame,nstats):
    x = design(frame)
    idx = frame.home_goals.to_numpy(dtype=int)*len(GRID)+frame.away_goals.to_numpy(dtype=int)
    if frame[["home_goals","away_goals"]].max().max()>=len(GRID):
        raise ValueError("Score outside supported grid")
    stats = STATS[:,:nstats]
    # Recency weighting is fixed for all folds and both models.
    w = 2.**(-(frame.date.max()-frame.date).dt.days.to_numpy()/1461)
    w /= w.sum()
    observed = x.T@(w[:,None]*stats[idx])
    def objective(flat):
        coef = flat.reshape(x.shape[1],nstats)
        logits = (x@coef)@stats.T+OFFSET
        z = logsumexp(logits,axis=1)
        p = np.exp(logits-z[:,None])
        value = w@(z-logits[np.arange(len(x)),idx])+.003*np.sum(coef**2)
        grad = x.T@(w[:,None]*(p@stats))-observed+.006*coef
        return value,grad.ravel()
    result = minimize(objective,np.zeros(x.shape[1]*nstats),jac=True,method="L-BFGS-B",
                      options={"maxiter":250,"ftol":1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(x.shape[1],nstats)


def distribution(x,coef):
    logits = (x@coef)@STATS[:,:coef.shape[1]].T+OFFSET
    return np.exp(logits-logsumexp(logits,axis=1,keepdims=True))


def experiment():
    OUT.mkdir(exist_ok=True)
    data,states = build(load_data())
    all_rows = []
    for year in range(2022,2026):
        season = f"{year}-{year+1}"
        train = data[data.season<season]
        test = data[(data.season==season)&(data.division==1)].copy()
        if len(test)!=1066 or train.date.max()>=test.date.min():
            raise ValueError("Season split failed")
        for model,n in [("independent",2),("joint",7)]:
            coef = fit(train,n)
            p = distribution(design(test),coef)
            test[[model+"_"+c for c in CLASSES]] = np.column_stack([p[:,LABEL==i].sum(axis=1) for i in range(3)])
            test[model+"_score_loss"] = -np.log(p[np.arange(len(test)),test.home_goals*13+test.away_goals])
            if year==2025 and model=="joint":
                np.save(OUT/"joint_coef.npy",coef)
        all_rows.append(test[KEYS+MARKET+["home_goals","away_goals"]+
                             [m+"_"+s for m in ["independent","joint"] for s in [*CLASSES,"score_loss"]]])
        print(season,len(train),flush=True)
    state_rows = [dict(league=l,team=t,date=str(day.date()),**dict(zip(CLUB,v))) for (l,t),(day,v) in states.items()]
    pd.DataFrame(state_rows).to_csv(OUT/"club_state.csv",index=False)
    frame = pd.concat(all_rows)
    frame.to_csv(OUT/"predictions.csv",index=False)
    old = pd.read_csv(ROOT/"results/transfer_shock/predictions.csv",parse_dates=["date"])
    frame = frame.merge(old[KEYS+BASE],on=KEYS,how="left",validate="1:1")
    rows = []
    for name,g in [("2022-25",frame[frame.season<"2025-2026"]),*frame.groupby("season")]:
        y = np.sign(g.home_goals-g.away_goals).astype(int).to_numpy()+1
        for model in ["joint","independent"]:
            for ref,cols in [("market",MARKET),("v12",BASE),("independent",["independent_"+c for c in CLASSES])]:
                valid = g[cols].notna().all(axis=1).to_numpy()
                if not valid.any() or ref==model:
                    continue
                def loss(columns):
                    return -np.log(g[columns].to_numpy()[valid][np.arange(valid.sum()),y[valid]])
                score,reference = loss([model+"_"+c for c in CLASSES]),loss(cols)
                delta = score-reference
                low,high = interval(delta,g.loc[valid,"date"].dt.to_period("W-SUN").astype(str).to_numpy())
                rows.append(dict(period=name,model=model,ref=ref,n=len(score),loss=score.mean(),
                                 reference=reference.mean(),delta=delta.mean(),low=low,high=high))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"metrics.csv",index=False)
    print(metrics[metrics.period.isin(["2022-25","2025-2026"])].to_string(index=False))


def predict(args):
    states = pd.read_csv(OUT/"club_state.csv")
    day = pd.Timestamp(args.date)
    if day<=pd.to_datetime(states.date).max() or args.home==args.away:
        raise ValueError("Use distinct teams and a date after the snapshot")
    lookup = {(r.league,r.team):(pd.Timestamp(r.date),np.array([getattr(r,k) for k in CLUB]))
              for r in states.itertuples()}
    if any((args.league,t) not in lookup for t in (args.home,args.away)):
        raise ValueError("Unknown club in snapshot")
    h,rh = get_state(lookup,(args.league,args.home),day,1)
    a,ra = get_state(lookup,(args.league,args.away),day,1)
    x = np.array([inputs(args.league,1,h,a,rh,ra)])
    p = distribution(x,np.load(OUT/"joint_coef.npy"))[0]
    best = int(p.argmax())
    print(json.dumps(dict(probabilities={c:float(p[LABEL==i].sum()) for i,c in enumerate(CLASSES)},
                          modal_score=[int(H[best]),int(A[best])],score_grid=p.reshape(13,13).tolist())))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    sub.add_parser("train")
    fc = sub.add_parser("predict")
    for field in ["league","date","home","away"]:
        fc.add_argument("--"+field,required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        experiment() if args.action=="train" else predict(args)


