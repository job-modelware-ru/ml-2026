"""Independent multi-task model on aligned pre-match feature families."""
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from division_market_state import division_history
from dynamic_xg_experiment import build_ratings,RATINGS
from enriched_features_experiment import all_league_features,load_enriched,GROUPS
from lagged_price_revision import features as revisions,COLUMNS as REV
from market_residual import interval
from table_stakes import ROOT,KEYS,CLASSES,BASE,MARKET

OUT = ROOT/"results/joint_feature_model"


def assemble():
    raw = load_enriched()
    data = all_league_features(raw).merge(build_ratings(raw,.05),on=KEYS,validate="1:1")
    football = list(GROUPS["full"])+RATINGS
    historic = pd.read_csv(ROOT/"data/division_market_matches.csv",parse_dates=["date"])
    config = dict(process=.4,market_noise=.2,xg_weight=2.,conversion_std=.15,venue_std=0.,goal_weight=.5)
    state,_,_ = division_history(historic,config,division_gap=.6,include_lower=True)
    market = [c for c in state if c not in KEYS]
    data = data.merge(state,on=KEYS,validate="1:1")
    prices = pd.read_csv(ROOT/"data/market_state_history.csv",parse_dates=["date"])
    data = data.merge(revisions(prices),on=KEYS,validate="1:1").merge(prices[KEYS+MARKET],on=KEYS,validate="1:1")
    squad = []
    for path in ["roster_history/features.csv","historical_valuations/features_lag30.csv",
                 "transfer_shock/inputs_lag7_half30.csv"]:
        frame = pd.read_csv(ROOT/"results"/path,parse_dates=["date"])
        cols = [c for c in frame if c not in KEYS]
        data = data.merge(frame[KEYS+cols],on=KEYS,validate="1:1")
        squad.extend(cols)
    if len(data)!=6396:
        raise ValueError(f"Incomplete archive: {len(data)}")
    return data,dict(history=market+REV,football=football,squad=squad)


def train(train_frame,test,columns,save=None,*,objective='mixed',steps=300,market_weight=.75,teacher_columns=None):
    x = train_frame[columns].to_numpy(dtype=float)
    med = np.nanmedian(x,axis=0)
    med = np.nan_to_num(med)
    x = np.where(np.isfinite(x),x,med)
    mu,sigma = x.mean(axis=0),x.std(axis=0).clip(.0001)
    def prepare(frame):
        a = frame[columns].to_numpy(dtype=float)
        a = np.where(np.isfinite(a),a,med)
        return np.column_stack([np.ones(len(a)),np.clip((a-mu)/sigma,-5,5)])
    x = prepare(train_frame)
    if not 0<=market_weight<=1:
        raise ValueError("Invalid market share")
    m = train_frame[MARKET if teacher_columns is None else teacher_columns].to_numpy()
    y = np.eye(3)[np.sign(train_frame.home_goals-train_frame.away_goals).to_numpy(dtype=int)+1]
    q = np.where(np.isfinite(m).all(axis=1)[:,None],market_weight*m+(1-market_weight)*y,y)
    if objective=="outcome":
        q = y
    elif objective=="two_stage":
        q = np.where(np.isfinite(m).all(axis=1)[:,None],m,y)
    elif objective!="mixed":
        raise ValueError("Unknown training objective")
    xg = np.log1p(train_frame[["home_xg","away_xg"]].to_numpy())
    valid = np.isfinite(xg)
    w = 2.**(-(train_frame.date.max()-train_frame.date).dt.days.to_numpy()/730)
    w /= w.sum()
    rng = np.random.default_rng(42)
    params = [np.zeros((x.shape[1],5)),rng.normal(0,.15/np.sqrt(x.shape[1]),(x.shape[1],12)),
              rng.normal(0,.02,(12,5))]
    avg = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    for iteration in range(1,1+steps+(300 if objective=="two_stage" else 0)):
        fine = objective=="two_stage" and iteration>300
        step = iteration-300 if fine else iteration
        if fine and step==1:
            q = y
            for state in avg+var:
                state.fill(0)
        rate = .002 if fine else .012
        linear,hidden,head = params
        h = np.tanh(x@hidden)
        out = x@linear+h@head
        err = np.column_stack([softmax(out[:,:3],axis=1)-q,
                               .25*np.where(valid,out[:,3:]-xg,0)])*w[:,None]
        gradients = [x.T@err, x.T@((err@head.T)*(1-h*h)), h.T@err]
        for j,(p,grad) in enumerate(zip(params,gradients)):
            shrink = p.copy()
            if j<2:
                shrink[0] = 0
            grad += .025*shrink
            avg[j] = .9*avg[j]+.1*grad
            var[j] = .999*var[j]+.001*grad**2
            p -= rate*(avg[j]/(1-.9**step))/(np.sqrt(var[j]/(1-.999**step))+1e-8)
    if save is not None:
        np.savez_compressed(save,columns=np.array(columns),median=med,mean=mu,scale=sigma,
                            linear=params[0],hidden=params[1],head=params[2])
    xt = prepare(test)
    logits = xt@params[0]+np.tanh(xt@params[1])@params[2]
    return softmax(logits[:,:3],axis=1)


def main():
    OUT.mkdir(exist_ok=True)
    data,groups = assemble()
    parts = []
    for season in sorted(data.season.unique())[-3:]:
        past = data[data.season<season]
        fold = data[data.season==season]
        if past.date.max()>=fold.date.min() or len(fold)!=1066:
            raise ValueError("Invalid split")
        result = fold[KEYS+MARKET+["home_goals","away_goals"]].copy()
        for omitted in ["none",*groups]:
            columns = [c for name,cols in groups.items() if name!=omitted for c in cols]
            save = OUT/"core_2024_25.npz" if omitted=="none" and season=="2024-2025" else None
            p = train(past,fold,columns,save)
            np.testing.assert_allclose(p.sum(axis=1),1)
            result[[omitted+"_"+c for c in CLASSES]] = p
        parts.append(result)
    pred = pd.concat(parts)
    ref = pd.read_csv(ROOT/"results/transfer_shock/predictions.csv",parse_dates=["date"])
    pred = pred.merge(ref[KEYS+BASE],on=KEYS,validate="1:1")
    if len(pred)!=3198:
        raise ValueError("Incomplete comparison")
    pred.to_csv(OUT/"predictions.csv",index=False)
    (OUT/"features.json").write_text(json.dumps(groups,indent=2))
    rows = []
    for period,g in [("all",pred),*pred.groupby("season")]:
        idx = np.arange(len(g)),np.sign(g.home_goals-g.away_goals).to_numpy(dtype=int)+1
        def loss(prefix):
            return -np.log(g[[prefix+"_"+c for c in CLASSES]].to_numpy()[idx])
        for method in ["none",*groups]:
            for baseline in (["transfer","early_market_p"] if method=="none" else ["none"]):
                a,b = loss(method),loss(baseline)
                lo,hi = interval(a-b,g.date.dt.to_period("W-SUN").astype(str).to_numpy())
                rows.append(dict(period=period,omitted=method,ref=baseline,n=len(g),loss=a.mean(),
                                 reference=b.mean(),delta=(a-b).mean(),low=lo,high=hi))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"metrics.csv",index=False)
    print(metrics.query("period=='all' or (omitted=='none' and ref=='transfer')").to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()


