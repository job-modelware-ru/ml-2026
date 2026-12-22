"""Learn predictable shifts from past club prices with season-forward validation."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from external_rating import forecast
from standalone_score import load_data, build, FEATURES
from table_stakes import ROOT, KEYS, CLASSES, MARKET
from market_residual import interval

OUT = ROOT/"results/price_innovation"
CLOSE = ["source_p_"+c for c in CLASSES]


def coordinates(p):
    a,d,h = np.log(p).T
    return np.column_stack([h-a,d-(a+h)/2])


def sequence(data):
    parts = []
    for _,g in data[data.division==1].groupby("league"):
        g = g.copy()
        inputs = g.rename(columns=dict(zip(CLOSE,["closing"+c for c in CLASSES])))
        inputs = inputs.assign(HomeTeam=g.home,AwayTeam=g.away)
        prior = forecast(inputs,.05,.18)
        g[["strength_prior","draw_prior"]] = coordinates(prior.loc[g.index].to_numpy())
        memory = defaultdict(lambda:deque(maxlen=10))
        records = []
        for day,batch in g.groupby("date",sort=True):
            for r in batch.itertuples():
                row = {}
                for side in ["home","away"]:
                    history = list(memory[getattr(r,side)])
                    for length in (2,8):
                        values = history[-length:]
                        for j,key in enumerate(["strength","draw","goals"]):
                            row[f"{side}_{key}_{length}"] = sum(v[j] for v in values)/(len(values)+1)
                records.append({**{k:getattr(r,k) for k in KEYS},**row})
            for r in batch.itertuples():
                price = np.array([[getattr(r,k) for k in CLOSE]])
                if not(np.isfinite(price).all() and (price>0).all()):
                    continue
                s,d = coordinates(price)[0]-[r.strength_prior,r.draw_prior]
                margin = r.home_goals-r.away_goals
                memory[r.home].append([s,d,margin])
                memory[r.away].append([-s,d,-margin])
        parts.append(g.merge(pd.DataFrame(records),on=KEYS,validate="1:1"))
    return pd.concat(parts,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    raw,_ = build(load_data())
    data = sequence(raw.reset_index(drop=True))
    data["month"] = data.date.dt.month
    predictors = FEATURES+["month","strength_prior","draw_prior"]+[
        f"{s}_{k}_{n}" for s in ["home","away"] for n in (2,8) for k in ["strength","draw","goals"]]
    history = []
    outputs = []
    for year in range(2022,2026):
        season = f"{year}-{year+1}"
        fit = data[(data.season<season)&data[CLOSE].notna().all(axis=1)]
        test = data[data.season==season].copy()
        if len(test)!=1066 or fit.date.max()>=test.date.min():
            raise ValueError("Invalid season boundary")
        prior = ["strength_prior","draw_prior"]
        y = coordinates(fit[CLOSE].to_numpy())-fit[prior].to_numpy()
        shifts = []
        for j in range(2):
            model = CatBoostRegressor(iterations=350,depth=4,learning_rate=.035,thread_count=4,
                                      random_seed=42,verbose=False,allow_writing_files=False)
            model.fit(fit[predictors],y[:,j])
            shifts.append(model.predict(test[predictors]))
            if year==2025:
                model.save_model(str(OUT/f"head_{j}.cbm"))
        selected = min([0,.5,1],key=lambda w:sum(v[w] for v in history)) if history else 0
        losses = {}
        labels = 1+np.sign(test.home_goals-test.away_goals).to_numpy(dtype=int)
        for w in [0,.5,1]:
            s,d = (test[prior].to_numpy()+w*np.column_stack(shifts)).T
            p = softmax(np.stack([-s/2,d,s/2],axis=1),axis=1)
            losses[w] = -np.log(p[np.arange(len(p)),labels]).sum()
            for col,values in zip(CLASSES,p.T):
                test[f"w{w}_{col}"] = values
            if w==selected:
                test[CLASSES] = p
        test["weight"] = selected
        test["train_games"] = len(fit)
        history.append(losses)
        outputs.append(test)
    frame = pd.concat(outputs)
    prev = pd.read_csv(ROOT/"results/standalone_score/predictions.csv",parse_dates=["date"])
    joint = ["joint_"+c for c in CLASSES]
    frame = frame.merge(prev[KEYS+joint],on=KEYS,validate="1:1")
    frame[KEYS+["weight","train_games","home_goals","away_goals"]+CLASSES+MARKET+
          [f"w{w}_{c}" for w in [0,.5,1] for c in CLASSES]].to_csv(OUT/"predictions.csv",index=False)
    rows = []
    for season,g in frame.groupby("season"):
        idx = np.arange(len(g)),1+np.sign(g.home_goals-g.away_goals).to_numpy(dtype=int)
        for ref,cols in [("market",MARKET),("previous",joint),("filter",["w0_"+c for c in CLASSES])]:
            loss = -np.log(g[CLASSES].to_numpy()[idx])
            other = -np.log(g[cols].to_numpy()[idx])
            gap = loss-other
            low,high = interval(gap,g.date.dt.to_period("W-SUN").astype(str).to_numpy())
            rows.append(dict(season=season,weight=g.weight.iloc[0],n=len(g),ref=ref,model=loss.mean(),
                             reference=other.mean(),delta=gap.mean(),low=low,high=high))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"metrics.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
