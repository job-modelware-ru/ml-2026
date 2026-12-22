"""Independent draw and decisive-home classifiers with previous-season selection."""
from collections import defaultdict,deque
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit,i0e
from threadpoolctl import threadpool_limits

from joint_feature_pooled import feature_history,ROOT,KEYS,CLASSES,BASE,MARKET
from market_residual import interval

OUT = ROOT/"results/independent_binary_heads"
DRAW = ["state_D","total","balance","both_low","p00","p11","resid_product","low_draw",
        "total_xg","balance_xg","draw_tendency_14","draw_tendency_90","abs_elo_diff",
        "abs_relative_strength_14","shots_total_30","on_target_total_30"]
SIDE = ["state_log_ratio","relative_strength_14","relative_strength_90","elo_diff","points_diff",
        "goals_for_diff","goals_against_diff","xg_for_diff","xg_against_diff","rest_days_diff",
        "promoted_diff","xg_log_ratio","value_log_total_diff","past_roster_production_diff",
        "past_roster_residual_diff","net_transfer","shots_diff_30","on_target_diff_30",
        "diff_rest","form_diff","core_diff"]


def features(data):
    f = data.sort_values("date").reset_index(drop=True).copy()
    h,a = f.home_rate,f.away_rate
    f["total"],f["balance"] = h+a,abs(np.log(h/a))
    f["p00"] = np.exp(-h-a)
    f["p11"] = f.p00*h*a
    f["both_low"] = f.p00*(1+h)*(1+a)
    z = 2*np.sqrt(h*a)
    f["poisson_draw"] = np.exp(z-h-a)*i0e(z)
    f["total_xg"] = f.home_expected_xg+f.away_expected_xg
    f["xg_log_ratio"] = np.log(f.home_expected_xg/f.away_expected_xg)
    f["balance_xg"] = abs(f.xg_log_ratio)
    f["state_log_ratio"] = np.log(f.state_H/f.state_A)
    f["net_transfer"] = f.home_net_fraction-f.away_net_fraction
    for c in ["elo_diff","relative_strength_14"]:
        f["abs_"+c] = abs(f[c])
    memory = defaultdict(lambda:deque(maxlen=24))
    cov = np.zeros((len(f),2))
    for day,batch in f.groupby("date",sort=True):
        updates = []
        for r in batch.itertuples():
            clubs = [(r.league,r.home),(r.league,r.away)]
            hist = [v for club in clubs for v in memory[club]]
            if hist:
                cov[r.Index] = np.sum(hist,axis=0)/(len(hist)+10)
            residual = np.clip((r.home_goals-r.home_rate)*(r.away_goals-r.away_rate),-5,5)
            low = float(r.home_goals==r.away_goals and r.home_goals<=1)-(r.p00+r.p11)
            updates.extend((club,(residual,low)) for club in clubs)
        for club,value in updates:
            memory[club].append(value)
    f[["resid_product","low_draw"]] = cov
    return f


def labels(f):
    return np.sign(f.home_goals-f.away_goals).to_numpy(dtype=int)+1


def fit_predict(past,test,head,market_share,penalty):
    cols = DRAW if head=="A" else SIDE
    raw = past[cols].to_numpy(float)
    median = np.nan_to_num(np.nanmedian(raw,axis=0))
    clean = np.where(np.isfinite(raw),raw,median)
    mean,sd = clean.mean(axis=0),clean.std(axis=0).clip(.0001)
    rng = np.random.default_rng(42)
    proj = rng.normal(size=(len(cols),24))/np.sqrt(len(cols))
    def design(f):
        v = f[cols].to_numpy(float)
        v = np.clip((np.where(np.isfinite(v),v,median)-mean)/sd,-5,5)
        if head=="B":
            v = np.column_stack([v,np.tanh(v@proj)])
        return np.column_stack([np.ones(len(f)),v])
    def offset(f):
        return logit(f.poisson_draw.to_numpy()) if head=="A" else f.state_log_ratio.to_numpy()
    y = labels(past)
    m = past[MARKET].to_numpy()
    if head=="A":
        mass = np.ones(len(y))
        positives = market_share*m[:,1]+(1-market_share)*(y==1)
    else:
        mass = market_share*(1-m[:,1])+(1-market_share)*(y!=1)
        positives = market_share*m[:,2]+(1-market_share)*(y==2)
    w = 2**(-(past.date.max()-past.date).dt.days.to_numpy()/730)
    w /= (w*mass).sum()
    x,base = design(past),offset(past)
    def objective(b):
        t = base+x@b
        return (w@(mass*np.logaddexp(0,t)-positives*t)+penalty*(b@b)/2,
                x.T@(w*(mass*expit(t)-positives))+penalty*b)
    opt = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    return expit(offset(test)+design(test)@opt.x)


def join_heads(d,h):
    return np.column_stack([(1-d)*(1-h),d,(1-d)*h])


def binary_losses(p,y,head):
    if head=="B":
        p,y = p[y!=1],y[y!=1]
    return -np.log(np.where(y==(1 if head=="A" else 2),p,1-p))


def run(data):
    OUT.mkdir(exist_ok=True)
    data = features(data)
    if data[MARKET].isna().any().any():
        raise ValueError("Missing teacher")
    prior = {}
    outputs,settings = [],[]
    for season in sorted(data.season.unique())[-4:]:
        past,f = data[data.season<season],data[data.season==season]
        if past.date.max()>=f.date.min() or len(f)!=1066:
            raise ValueError("Unexpected fold")
        current = {}
        part = f[KEYS+MARKET+["home_goals","away_goals"]].copy()
        for head in ["A","B"]:
            configs = list(product([.75,.9,1.],[.001,.02]))
            choice = min(configs,key=lambda k:prior[head,k]) if prior else None
            for k in configs:
                p = fit_predict(past,f,head,*k)
                val = binary_losses(p,labels(f),head).mean()
                current[head,k] = val
                settings.append(dict(season=season,head=head,share=k[0],penalty=k[1],loss=val,
                                     chosen=k==choice,previous_loss=prior.get((head,k),np.nan)))
                if k==choice:
                    part["head_"+head] = p
        if prior:
            outputs.append(part)
        prior = current
    f = pd.concat(outputs)
    joint = pd.read_csv(ROOT/"results/market_teacher_grid/predictions.csv",parse_dates=["date"])
    jointcols = ["selected_"+c for c in CLASSES]
    f = f.merge(joint[KEYS+jointcols+BASE],on=KEYS,validate="1:1")
    if len(f)!=3198:
        raise ValueError("Incomplete test")
    old = f[jointcols].to_numpy()
    d,h = old[:,1],old[:,2]/(old[:,0]+old[:,2])
    models = dict(joint=old,new_A=join_heads(f.head_A,h),new_B=join_heads(d,f.head_B),
                  both=join_heads(f.head_A,f.head_B),v12_draw_joint_side=join_heads(f.transfer_D,h),
                  v12=f[BASE].to_numpy(),market=f[MARKET].to_numpy())
    rows = []
    weeks = f.date.dt.to_period("W-SUN").astype(str).to_numpy()
    y = labels(f)
    idx = np.arange(len(y)),y
    for name,p in models.items():
        np.testing.assert_allclose(p.sum(axis=1),1)
        f[[name+"_"+c for c in CLASSES]] = p
        parts = [binary_losses(p[:,1],y,"A"),binary_losses(p[:,2]/(1-p[:,1]),y,"B")]
        loss = -np.log(p[idx])
        np.testing.assert_allclose(loss.sum(),sum(v.sum() for v in parts))
        delta = loss+np.log(old[idx])
        lo,hi = interval(delta,weeks)
        rows.append(dict(model=name,n=len(y),n_decisive=(y!=1).sum(),loss=loss.mean(),
                         draw_loss=parts[0].mean(),winner_loss=parts[1].mean(),delta=delta.mean(),low=lo,high=hi))
    f.to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(settings).to_csv(OUT/"selection.csv",index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"metrics.csv",index=False)
    print(metrics.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(feature_history()[0])
