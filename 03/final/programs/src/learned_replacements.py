"""Conditional choice of a replacement from the previously observed squad."""
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from dated_squad import project,role_group,adjust
from availability_projection import load_minutes
from player_market import load_rosters
from import_lineups import CACHE,ROOT

OUT = ROOT/"results/learned_replacements"
CUTOFF = pd.Timestamp("2024-07-01")


def options(p,base,excluded,roles,games):
    role = roles.get(p,"")
    ids = sorted(i for i in base if i not in excluded and i in roles and
                 (roles[i]=="Goalkeeper")== (role=="Goalkeeper") and base[i][2]<89.99)
    missing = [m for _,m,_ in games[-24:] if m.get(p,0)<20]
    rows = []
    for i in ids:
        app,start,m = base[i]
        last = games[-1][1].get(i,0)/90 if games else 0
        gain = (sum(min(90,g.get(i,0))-m for g in missing)/(3+len(missing)))/90
        same = float(roles[i]==role)
        group = float(role_group(roles[i])==role_group(role))
        rows.append([app,start,m/90,(m/90)**2,last,gain,same,group,same*gain,
                     group*gain,group*(1-start),start*app])
    return ids,np.asarray(rows,dtype=float)


def replacement(base,excluded,roles,games,beta):
    after = {i:v.copy() for i,v in base.items()}
    for p in excluded & base.keys():
        after[p][:] = 0
    changes = []
    for p in sorted(excluded & base.keys()):
        ids,x = options(p,base,excluded,roles,games)
        left = base[p][2]
        if ids and left>0:
            w = softmax(x@beta)
            room = np.array([90-after[i][2] for i in ids])
            allocated = np.zeros(len(ids))
            while left>1e-8 and (room>1e-8).any():
                active = w*(room>1e-8)
                take = np.minimum(room,left*active/active.sum())
                allocated += take
                room -= take
                left -= take.sum()
            for i,m in zip(ids,allocated):
                if m<=0:
                    continue
                after[i][2] += m
                after[i][0] = max(after[i][0],after[i][2]/90)
                after[i][1] = min(after[i][0],after[i][1]+base[p][1]*m/base[p][2])
                changes.append((p,i,m))
        if left>1e-8:
            changes.append((p,0,left))
    return after,changes


def train():
    fixtures,starters = load_rosters()
    minutes = load_minutes(fixtures)
    raw = pd.read_csv(CACHE/"game_lineups.csv.gz",usecols=["game_id","club_id","player_id","position"])
    raw = raw[raw.game_id.isin(fixtures.game_id)].dropna(subset=["position"])
    positions = {(game,club):dict(zip(f.player_id,f.position)) for (game,club),f in raw.groupby(["game_id","club_id"])}
    past,roles = defaultdict(list),defaultdict(dict)
    cases = []
    for r in fixtures.sort_values("date").itertuples():
        cutoff = r.date-pd.Timedelta(days=1)
        for club in [r.home_club_id,r.away_club_id]:
            game = (r.game_id,club)
            actual,xi = minutes.get(game,{}),set(starters.get(game,()))
            if len(xi)!=11 or sum(actual.values())<900:
                continue
            hist = [g for g in past[club][-25:] if g[0]<cutoff]
            base = project(hist,cutoff)
            role = {i:pos for i,(date,pos) in roles[club].items() if date<cutoff}
            absent = {i for i,v in base.items() if v[1]>=.65 and actual.get(i,0)==0}
            if len(hist)>=8 and len(absent)==1:
                p = next(iter(absent))
                ids,x = options(p,base,absent,role,hist)
                gains = [min(90,actual.get(i,0))-base[i][2] if i in xi else -100 for i in ids]
                if gains and max(gains)>0:
                    winner = int(np.argmax(gains))
                    _,moves = adjust(base,absent,role,hist)
                    old = max(moves,key=lambda m:m[2])[1] if moves else 0
                    cases.append((r.date,x,winner,old==ids[winner],
                                  np.array([role[i]==role.get(p) for i in ids])))
            past[club].append((r.date,actual,xi))
            roles[club].update({i:(r.date,pos) for i,pos in positions.get(game,{}).items()})
    training = [c for c in cases if c[0]<CUTOFF]
    X = np.vstack([c[1] for c in training])
    ix = np.cumsum([0]+[len(c[1]) for c in training[:-1]])
    selected = ix+np.array([c[2] for c in training])
    sizes = [len(c[1]) for c in training]
    def objective(b):
        z = X@b
        exp = np.exp(z-np.repeat(np.maximum.reduceat(z,ix),sizes))
        prob = exp/np.repeat(np.add.reduceat(exp,ix),sizes)
        loss = -np.log(prob[selected]).mean()+.002*(b@b)
        prob[selected] -= 1
        return loss,X.T@prob/len(selected)+.004*b
    opt = minimize(objective,np.zeros(X.shape[1]),method="L-BFGS-B",jac=True)
    if not opt.success:
        raise RuntimeError(opt.message)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"weights.json").write_text(json.dumps(dict(cutoff=str(CUTOFF.date()),beta=opt.x.tolist())))
    rows = []
    for date,x,winner,old,same in cases:
        if date<CUTOFF:
            continue
        prob = softmax(x@opt.x)
        rows.append(dict(date=date,old_hit=old,new_hit=prob.argmax()==winner,
                         same_position_probability=prob[same].sum(),same_position_observed=same[winner]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"conditional_test.csv",index=False)
    print("train",len(training),"test",len(df),df.mean(numeric_only=True).to_dict())


if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        train()
