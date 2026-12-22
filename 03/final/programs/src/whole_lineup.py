"""Compare v12 with sampled pre-match elevens and with the observed starting elevens."""
from collections import defaultdict,deque
import numpy as np
import pandas as pd
from dated_squad import role_group
from player_market import load_rosters,design_row,exposure,fit,correct
from table_stakes import ROOT,KEYS,CLASSES,BASE,MARKET
from import_lineups import CACHE
from market_residual import interval

OUT = ROOT/"results/whole_lineup"
N = 128


def sample(history,day,rng,member,club):
    recent = list(history)[-8:]
    if not recent:
        return None
    age = np.array([(day-d).days for d,_ in recent])
    w = 2.**(-(age-age.min())/28)
    w /= w.sum()
    mass,roles = defaultdict(float),{}
    patterns = []
    for weight,(_,xi) in zip(w,recent):
        for p,role in xi.items():
            if member.get(p)==club:
                mass[p] += weight
                roles[p] = role
        patterns.append(tuple(sorted(xi.values())))
    players = np.array(sorted(mass),dtype=int)
    if len(players)<11:
        return None
    groups = np.array([roles[p] for p in players])
    valid = [i for i,pat in enumerate(patterns) if all(sum(groups==r)>=pat.count(r) for r in set(pat))]
    if not valid:
        return None
    template = rng.choice(valid,size=N,p=w[valid]/w[valid].sum())
    order = np.log([mass[p] for p in players])+rng.gumbel(size=(N,len(players)))
    teams = []
    for i,t in enumerate(template):
        xi = []
        for role in sorted(set(patterns[t])):
            indices = np.flatnonzero(groups==role)
            best = indices[np.argsort(order[i,indices])[-patterns[t].count(role):]]
            xi.extend(players[best])
        teams.append(xi)
    return np.array(teams)


def main():
    OUT.mkdir(exist_ok=True)
    fx,starters = load_rosters()
    raw = pd.read_csv(CACHE/"game_lineups.csv.gz",usecols=["game_id","club_id","player_id","position","type"])
    raw = raw[raw.game_id.isin(fx.game_id)&raw.type.eq("starting_lineup")].copy()
    raw["role"] = raw.position.fillna("unknown").map(lambda v:role_group(v) if v!="unknown" else v)
    rolemap = {(g,c):dict(zip(t.player_id,t.role)) for (g,c),t in raw.groupby(["game_id","club_id"])}
    src = ROOT/"results/transfer_shock"
    rates = ["home_state_lograte","away_state_lograte"]
    for path,fields in [(ROOT/"data/enriched_matches.csv",["home_xg","away_xg"]),
                        (src/"predictions.csv",BASE+MARKET+["target"]),(src/"features.csv",rates)]:
        fx = fx.merge(pd.read_csv(path,parse_dates=["date"])[KEYS+fields],on=KEYS,how="left",validate="1:1")
    rows,ys,dates = [],[],[]
    for r in fx.itertuples():
        h = starters.get((r.game_id,r.home_club_id),())
        a = starters.get((r.game_id,r.away_club_id),())
        if len(set(h))!=11 or len(set(a))!=11 or not np.isfinite([r.home_xg,r.away_xg]).all():
            continue
        for home,own,opp,c,o,y in [(True,h,a,r.home_club_id,r.away_club_id,r.home_xg),
                                    (False,a,h,r.away_club_id,r.home_club_id,r.away_xg)]:
            rows.append(design_row(r.league,c,o,exposure(own),exposure(opp),home))
            ys.append(np.log1p(y))
            dates.append(r.date)
    weights = {}
    for season,fold in fx[fx.target.notna()].groupby("season"):
        cutoff = fold.date.min()
        idx = np.flatnonzero(pd.DatetimeIndex(dates)<cutoff)
        (v,b),_ = fit([rows[i] for i in idx],np.array(ys)[idx],pd.DatetimeIndex(dates)[idx],cutoff,.5,730)
        coef = dict(zip(v.get_feature_names_out(),b))
        weights[season] = {p:np.array([coef.get(f"player_{k}:{p}",0) for k in ("attack","vulnerability")])
                           for p in set(raw.player_id)}
    history = defaultdict(lambda:deque(maxlen=20))
    member = {}
    output,player_rows = [],[]
    for day,batch in fx.groupby("date",sort=True):
        updates = []
        for r in batch.itertuples():
            shifts,actual_shifts = [],[]
            observed = True
            sides = 0
            for club in [r.home_club_id,r.away_club_id]:
                xi = rolemap.get((r.game_id,club),{})
                observed &= len(xi)==11
                if len(xi)==11:
                    updates.append((club,xi))
                if pd.isna(r.target):
                    continue
                hist = history[club]
                rng = np.random.default_rng([42,int(club),int(r.game_id)])
                samples = sample(hist,day,rng,member,club)
                co = weights[r.season]
                def strength(ids):
                    return np.mean([co.get(i,np.zeros(2)) for i in ids],axis=0)
                typical = strength([i for _,team in hist for i in team]) if hist else np.zeros(2)
                actual_shifts.append(strength(xi)-typical if hist and len(xi)==11 else np.zeros(2))
                if samples is None:
                    shifts.append(np.zeros((N,2)))
                    continue
                sides += 1
                ids,counts = np.unique(samples,return_counts=True)
                lineup_strength = np.stack([co.get(i,np.zeros(2)) for i in ids])
                shifts.append(lineup_strength[np.searchsorted(ids,samples)].mean(axis=1)-typical)
                for p,n in zip(ids,counts):
                    player_rows.append((r.game_id,club,p,n/N,p in xi))
            if pd.isna(r.target):
                continue
            base = np.array([[getattr(r,k) for k in BASE]])
            rate = np.array([[getattr(r,k) for k in rates]])
            def project(h,a):
                delta = np.stack([h[...,0]+a[...,1],a[...,0]+h[...,1]],axis=-1)
                new = np.maximum(.05,np.expm1(np.log1p(np.exp(rate))+delta))
                return correct(base,rate,np.log(new)-rate,1).mean(axis=0)
            expected = project(*shifts)
            known = project(*actual_shifts) if observed else np.full(3,np.nan)
            row = {k:getattr(r,k) for k in KEYS+BASE+MARKET+["target","game_id"]}
            row.update(sampled_sides=sides,complete_xi=observed)
            for name,p in [("expected",expected),("known",known)]:
                row.update(dict(zip([name+"_"+c for c in CLASSES],p)))
            output.append(row)
        for club,xi in updates:
            history[club].append((day,xi))
            member.update(dict.fromkeys(xi,club))
    table = pd.DataFrame(output)
    if len(table)!=3198 or table.duplicated(KEYS).any():
        raise ValueError("Invalid fixture population")
    table.to_csv(OUT/"predictions.csv",index=False)
    players = pd.DataFrame(player_rows,columns=["game_id","club_id","player_id","start_probability","started"])
    players.to_csv(OUT/"player_probabilities.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    metrics = []
    for scope,g in [("all",table),*table.groupby("season")]:
        for model,ref in [("expected","transfer"),("expected","early_market_p"),("known","expected"),("known","transfer")]:
            f = g[g.complete_xi] if model=="known" else g
            idx = np.arange(len(f)),f.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
            def loss(name):
                p = f[[name+"_"+c for c in CLASSES]].to_numpy()
                np.testing.assert_allclose(p.sum(axis=1),1)
                return -np.log(p[idx])
            l,b = loss(model),loss(ref)
            low,high = interval(l-b,f.date.dt.to_period("W-SUN").astype(str).to_numpy())
            metrics.append(dict(scope=scope,model=model,ref=ref,n=len(f),loss=l.mean(),reference=b.mean(),
                                delta=(l-b).mean(),low=low,high=high))
    summary = pd.DataFrame(metrics)
    summary.to_csv(OUT/"metrics.csv",index=False)
    print(summary.to_string(index=False))
    print(table.sampled_sides.value_counts())


if __name__=="__main__":
    main()
