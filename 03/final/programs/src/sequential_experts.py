"""Prequential probability pooling using outcome-specific discounted expert scores."""
import numpy as np
import pandas as pd
from scipy.special import softmax

from cross_family_blend import CLASSES, KEYS, MARKET, ROOT, outcome
from market_residual import interval

EXPERTS = {"transfer":"transfer_shock", "boost":"categorical_boosting",
           "soft":"expanded_market_teacher", "predictive":"predictive_goal",
           "joint":"joint_goal_ranges", "ensemble":"market_opinion_pool",
           "bridge":"division_bridge"}
NAMES = ["split","single","fixed"]
PRIOR = np.array([.5]+[.5/(len(EXPERTS)-1)]*(len(EXPERTS)-1))


def cols(prefix):
    return [prefix+"_"+c for c in CLASSES]


def load():
    data = None
    for name,folder in EXPERTS.items():
        path = ROOT/"results"/folder
        warm = pd.read_csv(path/"validation_predictions.csv").query(
            "season == '2021-2022' and test_season == '2022-2023'")
        test = pd.read_csv(path/"predictions.csv")
        keys = KEYS+cols(name)
        table = pd.concat([warm[keys],test[keys+(MARKET if name=="transfer" else [])]])
        if data is None:
            data = table
        else:
            data = data.merge(table,on=KEYS,how="outer",validate="1:1")
        p = data[cols(name)].to_numpy()
        if not (np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1)):
            raise ValueError(f"Invalid forecasts from {folder}")
    if len(data)!=4264 or data.duplicated(KEYS[:-1]).any() or data.isna().drop(columns=MARKET).any().any():
        raise ValueError("Invalid aligned archive")
    data.date = pd.to_datetime(data.date)
    return data


def run(data):
    score = np.zeros((3,len(EXPERTS)))
    previous = data.date.min()
    outputs, weights = [],[]
    for day,batch in data.groupby("date",sort=True):
        score *= 2**(-(day-previous).days/365)
        previous = day
        w = softmax(np.log(PRIOR)+.25*score,axis=1)
        p = np.stack([batch[cols(name)].to_numpy() for name in EXPERTS],axis=1)
        draw = p[:,:,1]
        home = p[:,:,2]/(p[:,:,0]+p[:,:,2])
        d,h = draw@w[0],home@w[1]
        split = np.column_stack([(1-d)*(1-h),d,(1-d)*h])
        batch = batch.copy()
        for name,value in zip(NAMES,[split,np.einsum("nic,i->nc",p,w[2]),np.einsum("nic,i->nc",p,PRIOR)]):
            np.testing.assert_allclose(value.sum(axis=1),1)
            batch[cols(name)] = value
        outputs.append(batch)
        for task,values in zip(["draw","decisive_home","outcome"],w):
            weights.append(dict(date=day,task=task,**dict(zip(EXPERTS,values))))
        y = outcome(batch)
        decisive = y!=1
        score[0] += np.log(np.where(y[:,None]==1,draw,1-draw)).sum(axis=0)
        score[1] += np.log(np.where(y[decisive,None]==2,home[decisive],1-home[decisive])).sum(axis=0)
        score[2] += np.log(p[np.arange(len(y)),:,y]).sum(axis=0)
        score -= score.max(axis=1,keepdims=True)
    return pd.concat(outputs,ignore_index=True),pd.DataFrame(weights)


def main():
    data = load()
    pred,weights = run(data)
    test = pred[pred.season!="2021-2022"]
    stats = []
    for scope,g in [("all",test),*test.groupby("season"),*test.groupby("league")]:
        y = outcome(g)
        weeks = g.date.dt.to_period("W-SUN").astype(str).to_numpy()
        for name in NAMES:
            loss = -np.log(g[cols(name)].to_numpy()[np.arange(len(g)),y])
            for ref in ["transfer","early_market_p"]:
                other = -np.log(g[cols(ref)].to_numpy()[np.arange(len(g)),y])
                gap = loss-other
                low,high = interval(gap,weeks)
                stats.append(dict(scope=scope,n=len(g),model=name,ref=ref,loss=loss.mean(),
                                  difference=gap.mean(),low=low,high=high))
    out = ROOT/"results/sequential_experts"
    out.mkdir(exist_ok=True)
    test.to_csv(out/"predictions.csv",index=False)
    weights.to_csv(out/"weights.csv",index=False)
    metrics = pd.DataFrame(stats)
    metrics.to_csv(out/"metrics.csv",index=False)
    print(metrics.query("scope == 'all' or (model == 'split' and ref == 'transfer')").to_string(index=False))


if __name__=="__main__":
    main()
