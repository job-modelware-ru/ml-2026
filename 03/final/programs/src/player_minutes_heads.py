"""Four-head playing-time forecasts, calibrated to legal squad exposures."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import expit, logit, softmax

from advanced_experiment import goal_probabilities
from availability_projection import load_minutes
from dynamic_player_filter import appearance_history
from import_lineups import CACHE, KEYS, ROOT
from market_implied_goals import inverse_market
from market_residual import interval
from player_market import load_rosters
from player_rating_cadence import archive, cutoffs, strength
from player_skill_dimensions import states
from replacement_stints import fit_data
from player_minutes_features import CONTEXT, HISTORY, ROLES, features
from table_stakes import CLASSES

OUT = ROOT/"results/player_minutes_heads"
MODES = "ABCDE"
FORMATIONS = [(1,d,m,10-d-m) for d in range(3,6) for m in range(2,6) if 1<=10-d-m<=4]


def fit_heads(train, fields):
    starter = train.actual_start.eq(1)
    played = train.actual_minutes.gt(0)
    opts = dict(iterations=155,depth=5,learning_rate=.07,verbose=False,thread_count=5,
                random_seed=42,allow_writing_files=False)
    specs = [("start",CatBoostClassifier,train,train.actual_start),
             ("sub",CatBoostClassifier,train[~starter],played[~starter]),
             ("start_min",CatBoostRegressor,train[starter],train.actual_minutes[starter]),
             ("sub_min",CatBoostRegressor,train[~starter&played],train.actual_minutes[~starter&played])]
    return {name:cls(**opts).fit(subset[fields],target) for name,cls,subset,target in specs}


def forecast_heads(data):
    all_parts = []
    for season in sorted(data.season.unique())[-4:]:
        old = data[(data.season<season)&data.valid]
        test = data[data.season==season].copy()
        assert old.date.max()<test.date.min()
        for key,fields,pool in [("B",HISTORY,"history_pool"),("C",HISTORY+CONTEXT,"in_pool")]:
            models = fit_heads(old[old[pool]],fields)
            wanted = test[test[pool]]
            for name,m in models.items():
                values = m.predict_proba(wanted[fields])[:,1] if name in ["start","sub"] else m.predict(wanted[fields])
                test.loc[wanted.index,key+"_"+name] = values
        all_parts.append(test)
        print("Fitted minute heads",season,"player rows",len(test),flush=True)
    return pd.concat(all_parts,ignore_index=True)


def bounded(weights, caps, total):
    """Proportional projection with per-player upper bounds."""
    result = np.zeros(len(weights))
    active = caps>0
    remaining = total
    while active.any() and remaining>1e-10:
        index = np.flatnonzero(active)
        proposal = np.maximum(weights[index],1e-8)
        proposal *= remaining/proposal.sum()
        full = proposal>=caps[index]
        if not full.any():
            result[index] = proposal
            break
        capped = index[full]
        result[capped] = caps[capped]
        remaining -= caps[capped].sum()
        active[capped] = False
    return result


def enforce(pid, roles, formation, start, sub, start_min, sub_min, actual=None):
    """Create coherent starter marginals, modal XI and minute expectations."""
    pid,roles,start = np.asarray(pid),np.asarray(roles),np.asarray(start,dtype=float)
    sub,start_min,sub_min = [np.asarray(v,dtype=float) for v in (sub,start_min,sub_min)]
    if actual is None:
        counts = np.array([(roles==role).sum() for role in ROLES])
        admissible = [f for f in [formation,*FORMATIONS] if np.all(np.asarray(f)<=counts)]
        if not admissible:
            extra = np.maximum(0,np.array(formation)-counts)
            roles = np.append(roles,np.repeat(ROLES,extra))
            count = extra.sum()
            pid = np.append(pid,-np.arange(1,count+1))
            start = np.append(start,np.full(count,.001))
            sub = np.append(sub,np.zeros(count))
            start_min = np.append(start_min,np.full(count,85.))
            sub_min = np.append(sub_min,np.full(count,20.))
            admissible = [formation]
        rank = logit(start.clip(.001,.999))
        groups = [np.flatnonzero(roles==role) for role in ROLES]
        ordered = [ii[np.argsort(-rank[ii],kind="stable")] for ii in groups]
        selected = max(admissible,key=lambda form:sum(rank[ii[:n]].sum() for n,ii in zip(form,ordered))
                       -.75*np.abs(np.asarray(form)-formation).sum())
        p = np.zeros(len(pid))
        xi = set()
        for order,n in zip(ordered,selected):
            xi.update(pid[order[:n]])
            p[order] = bounded(start[order],np.ones(len(order)),n)
    else:
        xi = set(actual)
        p = np.isin(pid,list(xi)).astype(float)
    if len(xi)!=11 or not np.isclose(p.sum(),11):
        raise ValueError("Inconsistent starting squad")
    substitute_mass = (1-p)*sub.clip(0,1)
    if actual is None:
        keepers = roles=="keeper"
        substitute_mass[keepers] = 0.
        start_min[keepers] = 90.
    if substitute_mass.sum()>5:
        substitute_mass *= 5/substitute_mass.sum()
    raw = p*start_min.clip(1,90)+substitute_mass*sub_min.clip(1,90)
    minutes = bounded(raw,90*(p+substitute_mass),990.)
    np.testing.assert_allclose(minutes.sum(),990,atol=1e-7)
    assert np.all(minutes<=90+1e-8)
    return dict(zip(pid,p)),dict(zip(pid,minutes)),xi


def match_tables(f, sides, ratings):
    data = {(game,club):g for (game,club),g in f.groupby(["game_id","club_id"],sort=False)}
    output,metrics,individual = [],[],[]
    for game,club,side,formation,external,baseline,actual_xi,actual,valid in sides:
        g = data.get((game,club))
        if g is None:
            continue
        labeled = g.set_index("player_id")
        pool = g[g.history_pool]
        # The previous forecast for minutes remains numerically identical.
        base_p,_,base_xi = enforce(pool.player_id,pool.role,formation,pool.baseline_start,
                                  np.zeros(len(pool)),np.full(len(pool),90.),np.zeros(len(pool)))
        variants = {"A":(base_p,{p:90*w for p,w in baseline.items()},base_xi)}
        components = {}
        for label in ["B","C","D","E"]:
            head = "B" if label=="B" else "C"
            pool = g[g.history_pool if head=="B" else g.in_pool].copy()
            if label in ["C","D","E"]:
                pool = pool[~pool.ineligible]
            if label=="D" and not external:
                variants[label] = variants["C"]
                continue
            if label=="E" and valid:
                missing = actual_xi-set(pool.player_id)
                if missing:
                    pool = pd.concat([pool,labeled.loc[sorted(missing)].reset_index()],ignore_index=True)
            params = pool[[head+"_"+name for name in ["start","sub","start_min","sub_min"]]]
            start,sub,start_min,sub_min = params.fillna(dict(zip(params.columns,[.001,.05,79.,22.]))).to_numpy().T.copy()
            if label=="D":
                start = expit(logit(start.clip(.001,.999))+np.log(4)*pool.projected_xi.to_numpy())
            variants[label] = enforce(pool.player_id,pool.role,formation,start,sub,start_min,sub_min,
                                      actual_xi if label=="E" and valid else None)
            if label in ["B","C"]:
                components[label] = {p:tuple(v) for p,v in zip(pool.player_id,np.column_stack([start,sub,start_min,sub_min]))}
        season,day = g.season.iloc[0],g.date.iloc[0]
        rating = ratings[cutoffs(day,season)["D_no_red"]]
        record = {"game_id":game,"side":side,"external":external,"valid":valid}
        ids = sorted(set(g.player_id))
        for label,(ps,mins,xi) in variants.items():
            known = {p:m for p,m in mins.items() if p>0}
            ranked = rating.reindex(list(known)).fillna(0).to_numpy()
            record[label+"_strength"] = np.array(list(known.values()))@ranked/90
            if valid:
                probs = np.array([ps.get(p,0.) for p in ids])
                minute = np.array([mins.get(p,0.) for p in ids])
                true = np.array([min(90,actual.get(p,0)) for p in ids])
                start = np.isin(ids,list(actual_xi))
                metrics.append(dict(game_id=game,club_id=club,model=label,n=len(ids),
                                    abs_error=abs(minute-true).sum(),brier=((probs-start)**2).sum(),
                                    overlap=len(xi&actual_xi),
                                    actual_xi_covered=len(set(g.loc[g.in_pool,"player_id"])&actual_xi),
                                    anonymous_minutes=sum(m for p,m in mins.items() if p<0)))
        for p in ids:
            row = {"game_id":game,"club_id":club,"player_id":p,"actual_start":int(p in actual_xi),
                   "actual_minutes":min(90,actual.get(p,0)),"projected_xi":bool(labeled.loc[p,"projected_xi"])}
            for label,(ps,mins,xi) in variants.items():
                row.update({label+"_start":ps.get(p,0.),label+"_minutes":mins.get(p,0.),label+"_xi":p in xi})
            for label,values in components.items():
                row.update({label+"_raw_"+field:value for field,value in
                            zip(["p_start","p_sub","min_start","min_sub"],values.get(p,[np.nan]*4))})
            individual.append(row)
        output.append(record)
    return pd.DataFrame(output),pd.DataFrame(metrics),pd.DataFrame(individual)


def evaluate(fx, sides, player_metrics):
    f = archive().merge(fx[KEYS+["game_id"]],on=KEYS,validate="1:1")
    for side in ["home","away"]:
        g = sides[sides.side.eq(side)].drop(columns="side")
        f = f.merge(g.add_prefix(side+"_"),left_on="game_id",right_on=side+"_game_id",validate="1:1")
    assert len(f)==4264
    f["external"] = f.home_external|f.away_external
    base = f[["base_"+c for c in CLASSES]].to_numpy()
    rates = np.array([[r["market_log_home_rate"],r["market_log_away_rate"]] for r in map(inverse_market,base)])
    reference = goal_probabilities(*np.exp(rates).T)
    intercept = np.log(base)+f.news_shift.to_numpy()[:,None]*np.array([-.5,0,.5])
    for key in MODES:
        delta = .06*(f["home_"+key+"_strength"]-f["away_"+key+"_strength"]).to_numpy()
        p = goal_probabilities(*np.exp(rates+np.column_stack([delta,-delta])).T)
        f[[key+"_"+c for c in CLASSES]] = softmax(intercept+np.log(p/reference),axis=1)
    expected = pd.read_csv(ROOT/"results/player_rating_cadence/predictions.csv",parse_dates=["date"])
    aligned = f[KEYS].merge(expected[KEYS+["D_no_red_"+c for c in CLASSES]],on=KEYS,validate="1:1")
    np.testing.assert_allclose(f[["A_"+c for c in CLASSES]],aligned[["D_no_red_"+c for c in CLASSES]],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(f.loc[~f.external,["C_"+c for c in CLASSES]],f.loc[~f.external,["D_"+c for c in CLASSES]])
    scores,aux = [],[]
    for scope,g in [("archive",f[f.season.lt("2025-2026")]),("2025-2026",f[f.season.eq("2025-2026")]),
                    ("published_xi",f[f.external])]:
        idx = np.arange(len(g)),g.outcome.to_numpy(dtype=int)
        w = g.date.dt.to_period("W-SUN").astype(str).to_numpy()
        def loss(k):
            p = g[[k+"_"+c for c in CLASSES]].to_numpy()
            np.testing.assert_allclose(p.sum(axis=1),1)
            return -np.log(p[idx])
        for key in [*MODES,"market"]:
            val = loss(key)
            d = val-loss("A")
            lo,hi = interval(d,w)
            scores.append(dict(scope=scope,model=key,n=len(g),log_loss=val.mean(),vs_A=d.mean(),low=lo,high=hi,
                               vs_market=(val-loss("market")).mean()))
        p = player_metrics[player_metrics.game_id.isin(g.game_id)]
        for label,z in p.groupby("model"):
            aux.append(dict(scope=scope,model=label,sides=len(z),player_rows=z.n.sum(),mae=z.abs_error.sum()/z.n.sum(),
                            brier=z.brier.sum()/z.n.sum(),xi_correct=z.overlap.mean(),
                            actual_xi_covered=z.actual_xi_covered.mean(),anonymous_minutes=z.anonymous_minutes.mean()))
    metrics = pd.DataFrame(scores)
    detail = pd.DataFrame(aux)
    metrics.to_csv(OUT/"match_metrics.csv",index=False)
    detail.to_csv(OUT/"player_metrics.csv",index=False)
    f.to_csv(OUT/"match_predictions.csv",index=False)
    print(metrics.to_string(index=False),detail.to_string(index=False),sep="\n",flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fx,xi = load_rosters(include_2025_26=True)
    minutes = load_minutes(fx)
    f,sides = features(fx,xi,minutes)
    fitted = forecast_heads(f)
    del f
    cuts = {cutoffs(r.date,r.season)["D_no_red"] for r in fitted[["date","season"]].drop_duplicates().itertuples()}
    inputs = fit_data(fx,xi,separate=True,shot_directory=CACHE/"extension")
    ratings = strength(states(fx,xi,appearance_history(fx),cuts,segments_data=inputs))
    match,aux,individual = match_tables(fitted,sides,ratings)
    evaluate(fx,match,aux)
    individual.to_csv(OUT/"player_predictions.csv.gz",index=False,float_format="%.6f",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
