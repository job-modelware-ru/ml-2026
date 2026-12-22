"""Audit log market/model residuals by pre-match team conditions."""
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import Ridge
from shot_surprise import fetch,LEAGUES
from player_market import load_rosters
from import_lineups import CACHE,KEYS,ROOT
from table_stakes import MARKET,CLASSES
from market_residual import interval

OUT = ROOT/"results/market_information_context"
GROUPS = ["injury","coach","rotation","surge","slump","promotion","volume_style"]


def context():
    fx,xi = load_rosters()
    games = pd.read_csv(CACHE/"games.csv.gz",usecols=["game_id","home_club_manager_name","away_club_manager_name"])
    f = fx.merge(games,on="game_id",validate="1:1").merge(
        pd.read_csv(ROOT/"data/enriched_matches.csv",parse_dates=["date"])[KEYS+["home_xg","away_xg"]],on=KEYS,validate="1:1")
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(fetch,product(LEAGUES,range(2019,2025))))
    shots = pd.concat([t for t,_ in sources])
    shots.date = pd.to_datetime(shots.date)
    f = f.merge(shots[KEYS+["HS","AS"]],on=KEYS,validate="1:1")
    if len(f)!=6396:
        raise ValueError("Incomplete history")
    injuries = pd.read_csv(ROOT/"results/dated_squad/players.csv",parse_dates=["date"])
    injured = set(injuries.loc[injuries.out & injuries.usual_minutes.ge(45),["date","team"]].itertuples(index=False,name=None))
    divisions = pd.read_csv(ROOT/"data/division_market_matches.csv",usecols=["league","season","home","division"])
    mapping = divisions.drop_duplicates().set_index(["league","season","home"]).division.to_dict()
    past = defaultdict(lambda:deque(maxlen=12))
    played = defaultdict(int)
    records = []
    for day,batch in f.groupby("date",sort=True):
        updates = []
        for r in batch.itertuples():
            row = {k:getattr(r,k) for k in KEYS}
            style = []
            for side,team,club,xg,opp,shots_for in [
                ("home",r.home,r.home_club_id,r.home_xg,r.away_xg,r.HS),
                ("away",r.away,r.away_club_id,r.away_xg,r.home_xg,r.AS)]:
                history = list(past[club])
                season_key = (r.league,r.season,team)
                year = int(r.season[:4])
                former = mapping.get((r.league,f"{year-1}-{year}",team))
                promoted = float(former==2 and played[season_key]<5) if former else np.nan
                coach = rotation = change = np.nan
                if len(history)>=4:
                    managers = [h[0] for h in history[-4:]]
                    if all(pd.notna(m) for m in managers):
                        coach = float(any(m!=managers[-1] for m in managers[:-1]))
                if len(history)>=2:
                    first,last = history[-2][1],history[-1][1]
                    if len(first)==len(last)==11:
                        rotation = float(len(last-first)>=4)
                if len(history)>=11:
                    margins = np.array([h[2]-h[3] for h in history[-11:]])
                    change = margins[-3:].mean()-margins[:-3].mean()
                sample = np.array([[h[2],h[4]] for h in history[-8:]])
                style.append((sample[:,1].mean(),sample[:,0].sum()/sample[:,1].sum())
                             if len(sample)==8 and np.isfinite(sample).all() and sample[:,1].sum()>0 else (np.nan,np.nan))
                values = [float((day,team) in injured),coach,rotation,
                          float(change>=1) if np.isfinite(change) else np.nan,
                          float(change<=-1) if np.isfinite(change) else np.nan,promoted]
                row.update({side+"_"+k:v for k,v in zip(GROUPS,values)})
                updates.append((club,season_key,(getattr(r,side+"_club_manager_name"),
                               set(xi.get((r.game_id,club),())),xg,opp,shots_for)))
            ds,dq = np.subtract(*style)
            for side,sign in [("home",1),("away",-1)]:
                row[side+"_volume_style"] = float(sign*ds>=3 and sign*dq<=-.025) if np.isfinite([ds,dq]).all() else np.nan
            records.append(row)
        for club,key,record in updates:
            past[club].append(record)
            played[key] += 1
    return pd.DataFrame(records)


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT/"results/independent_binary_heads/predictions.csv",parse_dates=["date"])
    f = data.merge(context(),on=KEYS,validate="1:1").sort_values("date").reset_index(drop=True)
    if len(f)!=3198:
        raise ValueError("Invalid sample")
    p = f[["v12_draw_joint_side_"+c for c in CLASSES]].to_numpy()
    m = f[MARKET].to_numpy()
    y = 1+np.sign(f.home_goals-f.away_goals).to_numpy(dtype=int)
    r = np.log(m/p)
    ix = np.arange(len(f)),y
    g = r[ix]
    f["market_gain"] = g
    for j,c in enumerate(CLASSES):
        f["r_"+c] = r[:,j]
    weeks = f.date.dt.to_period("W-SUN").astype(str).to_numpy()
    _,week_idx = np.unique(weeks,return_inverse=True)
    nweek = week_idx.max()+1
    picks = np.random.default_rng(42).integers(nweek,size=(5000,nweek))
    def boot(values,mask):
        counts = np.bincount(week_idx,weights=mask,minlength=nweek)[picks].sum(axis=1)
        sums = np.bincount(week_idx,weights=np.where(mask,values,0),minlength=nweek)[picks].sum(axis=1)
        return np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
    rows,classes = [],[]
    def record_outcome(name, label, mask, sides):
        positions = np.arange(len(f)), np.broadcast_to(sides, len(f))
        forecast, price = p[positions], m[positions]
        observed = (y == sides).astype(float)
        shift = price - forecast
        brier_gain = (observed - forecast)**2 - (observed - price)**2
        shift_lo, shift_hi = np.nanquantile(boot(shift, mask), [.025, .975])
        gain_lo, gain_hi = np.nanquantile(boot(brier_gain, mask), [.025, .975])
        classes.append(dict(group=name, side=label, n=mask.sum(), log_ratio=r[positions][mask].mean(),
                            model=forecast[mask].mean(), market=price[mask].mean(), actual=observed[mask].mean(),
                            shift_low=shift_lo, shift_high=shift_hi, brier_gain=brier_gain[mask].mean(),
                            brier_low=gain_lo, brier_high=gain_hi))

    def summarize(name,yes,no):
        yes,no = np.asarray(yes),np.asarray(no)
        scores = boot(g,yes)
        diff = scores-boot(g,no) if no.any() else np.full_like(scores,np.nan)
        lo,hi = np.nanquantile(scores,[.025,.975])
        dlo,dhi = np.nanquantile(diff,[.025,.975]) if no.any() else (np.nan,np.nan)
        rows.append(dict(group=name,n=yes.sum(),n_other=no.sum(),gain=g[yes].mean(),low=lo,high=hi,
                         other=g[no].mean() if no.any() else np.nan,diff_low=dlo,diff_high=dhi))
        for j,c in enumerate(CLASSES):
            record_outcome(name, c, yes, j)
    summarize("all",np.ones(len(f),bool),np.zeros(len(f),bool))
    for k in GROUPS:
        h,a = f["home_"+k],f["away_"+k]
        yes = h.eq(1)|a.eq(1)
        no = h.eq(0)&a.eq(0)
        summarize(k,yes,no)
        one = (h.eq(1)&a.eq(0))|(a.eq(1)&h.eq(0))
        side = np.where(h.eq(1),2,0)
        if one.any():
            record_outcome(k, 'affected_win', one.to_numpy(), side)
    # Check whether these observable conditions can explain price adjustments usefully without current odds.
    cols = [s+"_"+k for k in GROUPS for s in ["home","away"]]
    x = f[cols].fillna(0).to_numpy()
    target = r-r.mean(axis=1,keepdims=True)
    checks = []
    for season in sorted(f.season.unique())[1:]:
        tr,te = (f.season<season).to_numpy(),(f.season==season).to_numpy()
        if f.date[tr].max()>=f.date[te].min():
            raise ValueError("Time overlap")
        head = Ridge(alpha=30).fit(x[tr],target[tr])
        for name,shift in [("context",head.predict(x[te])),("intercept",target[tr].mean(axis=0))]:
            probs = softmax(np.log(p[te])+shift,axis=1)
            f.loc[te,name+"_loss"] = -np.log(probs[np.arange(te.sum()),y[te]])
    valid = f.context_loss.notna()
    for ref,base in [("intercept",f.intercept_loss.to_numpy()),("model",-np.log(p[ix])),("market",-np.log(m[ix]))]:
        d = (f.context_loss.to_numpy()-base)[valid]
        lo,hi = interval(d,weeks[valid])
        checks.append(dict(reference=ref,n=len(d),model=f.context_loss[valid].mean(),baseline=base[valid].mean(),
                           difference=d.mean(),low=lo,high=hi))
    for name,obj in [("matches",f),("groups",pd.DataFrame(rows)),("outcomes",pd.DataFrame(classes)),("forward",pd.DataFrame(checks))]:
        obj.to_csv(OUT/(name+".csv"),index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(classes).query("side=='affected_win'").to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=="__main__":
    main()
