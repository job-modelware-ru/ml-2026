"""Nested stopping and objective selection on the common 115-feature archive."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from joint_feature_pooled import feature_history,train,OUT,KEYS,CLASSES,BASE,MARKET
from market_residual import interval

GRID = {"mixed":[300],"outcome":[50,150,300],"two_stage":[5,20,60]}


def loss(frame,p):
    y = 1+np.sign(frame.home_goals-frame.away_goals).to_numpy(dtype=int)
    np.testing.assert_allclose(p.sum(axis=1),1)
    return -np.log(p[np.arange(len(y)),y])


def main():
    data,cols = feature_history()
    dest = OUT.parent/"fusion_targets"
    dest.mkdir(exist_ok=True)
    records,outputs = [],[]
    seasons = sorted(data.season.unique())
    for i in range(len(seasons)-3,len(seasons)):
        fit = data[data.season<seasons[i-1]]
        valid = data[data.season==seasons[i-1]]
        past = data[data.season<seasons[i]]
        test = data[data.season==seasons[i]]
        if not fit.date.max()<valid.date.min()<=valid.date.max()<test.date.min():
            raise ValueError("Overlapping folds")
        part = test[KEYS+["home_goals","away_goals"]].copy()
        candidates = {}
        for mode,grid in GRID.items():
            scores = {}
            for steps in grid:
                p = train(fit,valid,cols,objective=mode,steps=steps)
                scores[steps] = loss(valid,p).mean()
                records.append(dict(test=seasons[i],validation=seasons[i-1],mode=mode,steps=steps,loss=scores[steps]))
            chosen = min(scores,key=scores.get)
            candidates[mode] = scores[chosen]
            p = train(past,test,cols,objective=mode,steps=chosen)
            part[[mode+"_"+c for c in CLASSES]] = p
        winner = min(candidates,key=candidates.get)
        part["selected_mode"] = winner
        part[CLASSES] = part[[winner+"_"+c for c in CLASSES]].to_numpy()
        outputs.append(part)
    pred = pd.concat(outputs)
    original = pd.read_csv(OUT/"pooled_predictions.csv",parse_dates=["date"])
    ref = pred.merge(original[KEYS+BASE+MARKET+CLASSES],on=KEYS,validate="1:1",suffixes=("","_archived"))
    if len(ref)!=3198:
        raise ValueError("Incomplete evaluation")
    np.testing.assert_allclose(ref[["mixed_"+c for c in CLASSES]],ref[[c+"_archived" for c in CLASSES]],atol=1e-10,rtol=0)
    scores = []
    baseline = loss(ref,ref[["mixed_"+c for c in CLASSES]].to_numpy())
    weeks = ref.date.dt.to_period("W-SUN").astype(str).to_numpy()
    for name,columns in [("selected",CLASSES),*[(m,[m+"_"+c for c in CLASSES]) for m in GRID],
                         ("v12",BASE),("market",MARKET)]:
        losses = loss(ref,ref[columns].to_numpy())
        d = losses-baseline
        lo,hi = interval(d,weeks)
        scores.append(dict(model=name,n=len(ref),loss=losses.mean(),delta=d.mean(),low=lo,high=hi))
    ref.to_csv(dest/"predictions.csv",index=False)
    pd.DataFrame(records).to_csv(dest/"validation.csv",index=False)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(dest/"metrics.csv",index=False)
    print(metrics.to_string(index=False))
    print(ref.selected_mode.value_counts())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
