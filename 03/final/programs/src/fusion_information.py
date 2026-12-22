"""Audit whether fusion disagreement adds outcome information conditional on v12."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from joint_feature_model import ROOT,OUT,KEYS,CLASSES,BASE,MARKET,interval

DEST = ROOT/"results/fusion_information"


def coordinates(p):
    return np.column_stack([logit(p[:,1]),np.log(p[:,2]/p[:,0])])


def fit_predict(x,r,y,idx,train,test,extra):
    mask = train & idx
    z = x[mask]
    features = np.column_stack([np.ones(mask.sum()),z,r[mask]])
    future = np.column_stack([np.ones(test.sum()),x[test],r[test]])
    if not extra:
        features,future = features[:,:2],future[:,:2]
    # Weak fixed shrinkage toward the original v12, in summed log-likelihood units.
    penalty = np.array([4.,4.,1.])[:features.shape[1]]
    def objective(b):
        t = z+features@b
        return (np.sum(np.logaddexp(0,t)-y[mask]*t)+.5*np.dot(penalty,b*b),
                features.T@(expit(t)-y[mask])+penalty*b)
    opt = minimize(objective,np.zeros(features.shape[1]),method="L-BFGS-B",jac=True)
    if not opt.success:
        raise RuntimeError(opt.message)
    return expit(x[test]+future@opt.x),opt.x


def main():
    DEST.mkdir(exist_ok=True)
    f = pd.read_csv(OUT/"pooled_predictions.csv",parse_dates=["date"])
    flags = ["first5_season","transfer_exposed_lag7"]
    v = pd.read_csv(ROOT/"results/transfer_shock/predictions.csv",parse_dates=["date"])
    f = f.merge(v[KEYS+flags],on=KEYS,validate="1:1").sort_values("date").reset_index(drop=True)
    assert len(f)==3198
    a,b,m = [f[c].to_numpy() for c in [CLASSES,BASE,MARKET]]
    y = 1+np.sign(f.home_goals-f.away_goals).to_numpy(dtype=int)
    ii = np.arange(len(y)),y
    f["gap"] = np.log(b[ii]/a[ii])
    f["market_gap"] = np.log(m[ii]/a[ii])
    f["draw_gap"] = np.log(np.where(y==1,b[:,1],1-b[:,1])/np.where(y==1,a[:,1],1-a[:,1]))
    f["side_gap"] = f.gap-f.draw_gap
    f["direction"] = 1-a[ii]/b[ii]
    f["max_difference"] = np.abs(a-b).max(axis=1)
    f["changed"] = a.argmax(axis=1)!=b.argmax(axis=1)
    weeks = f.date.dt.to_period("W-SUN").astype(str).to_numpy()
    rows = []
    def record(group,idx,col):
        d = f.loc[idx,col].to_numpy()
        if not len(d):
            return
        lo,hi = interval(d,weeks[idx])
        rows.append(dict(group=group,measure=col,n=len(d),mean=d.mean(),total=d.sum(),low=lo,high=hi))
    for group,idx in [("all",np.ones(len(f),bool)),("under3",f.max_difference<.03),
                      ("3to7",f.max_difference.between(.03,.07,inclusive="left")),
                      ("7plus",f.max_difference>=.07),("same",~f.changed),("changed",f.changed),
                      ("first5",f.first5_season),("later",~f.first5_season),
                      ("transfers",f.transfer_exposed_lag7),("no_transfers",~f.transfer_exposed_lag7)]:
        for col in ["gap","draw_gap","side_gap","direction","market_gap"]:
            record(group,idx,col)
    # Exploratory timing check. For each club retain the direction of the previous
    # fixture's price surprise relative to the archived v12 prediction.
    state = {}
    lag = np.full(len(f),np.nan)
    surprise = coordinates(m)[:,1]-coordinates(b)[:,1]
    shift = coordinates(a)[:,1]-coordinates(b)[:,1]
    for day,batch in f.groupby("date",sort=True):
        updates = {}
        for i,row in batch.iterrows():
            h,away = (row.league,row.home),(row.league,row.away)
            if h in state and away in state:
                lag[i] = state[h]-state[away]
            updates[h],updates[away] = surprise[i],-surprise[i]
        state.update(updates)
    f["previous_team_surprise"] = lag
    f["winner_logit_shift"] = shift
    for name,mask in [("prior_surprise_aligned",lag*shift>0),("prior_surprise_opposed",lag*shift<0)]:
        record(name,mask,"gap")
    print("Prior surprise correlation",pd.Series(lag).corr(pd.Series(shift)))
    x = coordinates(b)
    r = coordinates(a)-x
    weights = []
    eligible = f.season>f.season.min()
    for month in sorted(f.loc[eligible,"date"].dt.to_period("M").unique()):
        train = (f.date<month.start_time).to_numpy()
        test = (f.date.dt.to_period("M")==month).to_numpy()
        for name,extra in [("calibrated",False),("augmented",True)]:
            parts = []
            for j,(label,idx) in enumerate([(y==1,np.ones(len(y),bool)),(y==2,y!=1)]):
                pred,coef = fit_predict(x[:,j],r[:,j],label,idx,train,test,extra)
                parts.append(pred)
                weights.append(dict(month=str(month),model=name,task=j,n=int((idx&train).sum()),
                                    last_date=f.date[train].max(),beta_disagreement=coef[-1] if extra else np.nan))
            draw,home = parts
            p = np.column_stack([(1-draw)*(1-home),draw,(1-draw)*home])
            f.loc[test,name] = -np.log(p[np.arange(test.sum()),y[test]])
    f["conditional_delta"] = f.augmented-f.calibrated
    record("later_forward",eligible,"conditional_delta")
    f.to_csv(DEST/"matches.csv",index=False)
    pd.DataFrame(weights).to_csv(DEST/"monthly_fits.csv",index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST/"metrics.csv",index=False)
    print(summary.query("group=='all' or measure in ['gap','conditional_delta']").to_string(index=False))
    print("Forward losses",f.loc[eligible,["augmented","calibrated"]].mean().to_dict())


if __name__=="__main__":
    main()

