"""Use contextual process variance to update team attack and defence after matches."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from advanced_experiment import goal_probabilities
from import_lineups import CACHE, KEYS, ROOT
from market_implied_goals import inverse_market
from market_residual import interval
from player_market import load_rosters
from table_stakes import CLASSES

OUT = ROOT/"results/adaptive_team_dynamics"
MODES = ["constant","adaptive","personnel","form"]
Q_WEEK = .055**2
CONSTANT_GRID = {"scale_"+str(q):q for q in [.55,.8,1.,1.3,1.7,2.3]}


def context_history():
    fixtures, xi = load_rosters()
    manager_columns = ["game_id","home_club_manager_name","away_club_manager_name"]
    managers = pd.read_csv(CACHE/"games.csv.gz",usecols=manager_columns)
    xg = pd.read_csv(ROOT/"data/enriched_matches.csv",parse_dates=["date"])[KEYS+["home_xg","away_xg"]]
    fixtures = fixtures.merge(xg,on=KEYS,validate="1:1").merge(managers,on="game_id",validate="1:1")
    events = pd.read_csv(ROOT/"data/transfer_capital_events.csv",parse_dates=["available_at"])
    events = events[events.lag==7].drop_duplicates(["window","source_row","league","club","direction"])
    transfers = {k:np.sort(g.available_at.to_numpy()) for k,g in events.groupby(["league","club"])}
    return fixtures,xi,transfers


def prior(state, club, day):
    if club not in state:
        return np.zeros(2),np.full(2,.12**2),7
    mean,var,last = state[club]
    elapsed = (day-last).days
    assert elapsed>0
    persistence = 2**(-elapsed/730)
    return persistence*mean,persistence**2*var,min(elapsed,21)


def correction(home, away, pace, observed, multipliers):
    means = np.array([home[0],away[0]])
    variances = np.array([home[1],away[1]])
    elapsed = np.array([home[2],away[2]])
    rates = np.exp(pace+means[:,0]-means[::-1,1])
    observation_var = .2+.65*rates
    variance = variances+Q_WEEK*elapsed[:,None]/7*multipliers
    available = np.isfinite(observed)
    residual = np.where(available,observed-rates,0.)
    predicted_variance = observation_var+rates**2*(variance[:,0]+variance[::-1,1])
    standardized = residual/np.sqrt(predicted_variance)
    robust = np.maximum(1,abs(standardized)/1.5)
    noise = observation_var*robust**2
    total = noise+rates**2*(variance[:,0]+variance[::-1,1])
    gradient = np.column_stack([rates,-rates[::-1]])
    innovation = np.column_stack([residual,residual[::-1]])
    gain = variance*gradient/np.column_stack([total,total[::-1]])
    gain *= np.column_stack([available,available[::-1]])
    updated = np.clip(means+gain*innovation,-1.3,1.3)
    updated_var = variance-gain*gradient*variance
    assert (updated_var>0).all()
    return rates,updated,updated_var,np.where(available,standardized,np.nan),abs(gain*gradient)


def run_filters(fixtures, xi, transfers):
    updates, preds = [], []
    for league,group in fixtures.groupby("league",sort=True):
        states = {name:{} for name in [*MODES,*CONSTANT_GRID]}
        past = {}
        residuals = defaultdict(lambda:deque(maxlen=3))
        pace = np.log([1.5,1.2])
        for day,games in group.groupby("date",sort=True):
            staged = []
            pace_update = np.zeros(2)
            for r in games.itertuples():
                clubs = [r.home_club_id,r.away_club_id]
                observed = np.array([r.home_xg,r.away_xg])
                info, participants = [], []
                for club,team,manager in zip(clubs,[r.home,r.away],
                                             [r.home_club_manager_name,r.away_club_manager_name]):
                    squad = set(xi.get((r.game_id,club),()))
                    last_day,last_manager,last_squad = past.get(club,(day,None,set()))
                    known = pd.notna(manager) and pd.notna(last_manager)
                    coach = bool(known and manager!=last_manager)
                    stable = bool(known and not coach and len(squad)==len(last_squad)==11 and len(squad-last_squad)<=2)
                    history = transfers.get((league,team),np.array([],dtype="datetime64[ns]"))
                    end = history.searchsorted(day.to_datetime64(),side="left")
                    start = history.searchsorted((day-pd.Timedelta(days=30)).to_datetime64(),side="left")
                    fresh = history.searchsorted(last_day.to_datetime64(),side="left")
                    mass = bool(end-start>=4 and end>fresh)
                    recent = np.asarray(residuals[club])
                    persistent = (np.all(recent>=.35,axis=0)|np.all(recent<=-.35,axis=0)
                                  if len(recent)==3 else np.zeros(2,bool))
                    info.append((stable,coach,mass,persistent))
                    participants.append((club,manager if pd.notna(manager) else None,squad))
                personnel = np.array([4. if mass else 2.5 if changed else .55 if stable else 1.
                                      for stable,changed,mass,_ in info])
                runs = np.stack([i[3] for i in info])
                combined = np.where(runs,np.maximum(personnel[:,None],3),personnel[:,None])
                scales = {"constant":np.ones((2,2)), "adaptive":combined,
                          "personnel":np.repeat(personnel[:,None],2,axis=1),
                          "form":np.where(runs,3.,1.)}
                scales.update({k:np.full((2,2),q) for k,q in CONSTANT_GRID.items()})
                row = {k:getattr(r,k) for k in KEYS}
                row.update(home_xg=observed[0],away_xg=observed[1])
                model_updates = {}
                for mode in scales:
                    home,away = [prior(states[mode],club,day) for club in clubs]
                    result = correction(home,away,pace,observed,scales[mode])
                    rates,means,variance,z,gain = result
                    row.update({mode+"_home_xg":rates[0],mode+"_away_xg":rates[1]})
                    model_updates[mode] = (means,variance,gain)
                    if mode=="adaptive":
                        same_state_gain = correction(home,away,pace,observed,np.ones((2,2)))[4]
                    if mode=="constant":
                        # Use one common set of opponent-adjusted residuals for regime flags.
                        residual = np.column_stack([z,-z[::-1]])
                        pace_update += .006*np.nan_to_num(np.clip((observed-rates)/np.maximum(1,rates),-1.5,1.5),nan=0.)
                        isolated = (np.abs(residual)>1.5)&~runs
                for side,club,flags,res,isol in zip(["home","away"],clubs,info,residual,isolated):
                    stable,coach,mass,persist = flags
                    i = 0 if side=="home" else 1
                    for j,dimension in enumerate(["attack","defense"]):
                        update = dict(**{k:row[k] for k in KEYS},side=side,component=dimension,
                                      stable=stable,coach=coach,transfers=mass,persistent=persist[j],
                                      isolated=isol[j],variance_multiplier=combined[i,j],reference_residual=res[j],
                                      adaptive_state_constant_gain=same_state_gain[i,j])
                        for mode in MODES:
                            means,variance,gain = model_updates[mode]
                            update[mode+"_gain"] = gain[i,j]
                            update[mode+"_after"] = means[i,j]
                        updates.append(update)
                preds.append(row)
                staged.extend((*entry,{k:(v[0][i],v[1][i],day) for k,v in model_updates.items()},residual[i])
                               for i,entry in enumerate(participants))
            for club,manager,squad,posterior,error in staged:
                past[club] = day,manager,squad
                residuals[club].append(error)
                for mode,estimate in posterior.items():
                    states[mode][club] = estimate
            pace = np.clip(pace+pace_update,np.log(.65),np.log(2.4))
    return pd.DataFrame(preds),pd.DataFrame(updates)


def evaluate(history, updates):
    archive = pd.read_csv(ROOT/"results/relative_squad_strength/predictions.csv",parse_dates=["date"])
    f = archive.merge(history,on=KEYS,validate="1:1").sort_values("date").reset_index(drop=True)
    assert len(history)==6396 and len(f)==len(archive)==3198
    target = f.outcome.to_numpy(dtype=int)
    raw = f[["absolute_"+c for c in CLASSES]].to_numpy()
    rates = np.array([[r["market_log_home_rate"],r["market_log_away_rate"]] for r in map(inverse_market,raw)])
    base = goal_probabilities(*np.exp(rates).T)
    ref = f[["constant_home_xg","constant_away_xg"]].to_numpy()
    observed = f[["home_xg","away_xg"]].to_numpy()

    def tilted(indices, scale):
        delta = np.log(f[["adaptive_home_xg","adaptive_away_xg"]].to_numpy()[indices]/ref[indices])
        p = goal_probabilities(*np.exp(rates[indices]+scale*delta).T)
        return softmax(np.log(raw[indices])+np.log(p/base[indices]),axis=1)

    index = np.arange(len(f))
    probs = {k:f[[k+"_"+c for c in CLASSES]].to_numpy() for k in ["absolute","v12","market"]}

    # Additional control: choose one constant process scale on the last pre-test season.
    validation = history[history.season=="2021-2022"].merge(
        pd.read_csv(ROOT/"data/enriched_matches.csv",parse_dates=["date"])[KEYS+["home_goals","away_goals"]],
        on=KEYS,validate="1:1")
    outcomes = 1+np.sign(validation.home_goals-validation.away_goals).to_numpy(dtype=int)
    tuning = []
    for name,q in CONSTANT_GRID.items():
        p = goal_probabilities(validation[name+"_home_xg"],validation[name+"_away_xg"])
        tuning.append(dict(name=name,multiplier=q,validation_log_loss=-np.log(p[np.arange(len(p)),outcomes]).mean()))
    choice = min(tuning,key=lambda row:row["validation_log_loss"])["name"]
    pd.DataFrame(tuning).assign(selected=lambda d:d.name==choice).to_csv(OUT/"constant_tuning.csv",index=False)
    for side in ["home","away"]:
        f["constant_tuned_"+side+"_xg"] = f[choice+"_"+side+"_xg"]
    models_xg = [*MODES,"constant_tuned"]
    rows = []
    for k in models_xg:
        mu = f[[k+"_home_xg",k+"_away_xg"]].to_numpy()
        probs[k] = goal_probabilities(*mu.T)
        rows.append(dict(model=k,mean_xg_loss=np.nanmean(np.where(np.isfinite(observed),mu-observed*np.log(mu),np.nan)),
                         xg_mae=np.nanmean(abs(mu-observed))))
    pd.DataFrame(rows).to_csv(OUT/"xg_metrics.csv",index=False)
    probs["hybrid_adaptive"] = tilted(index,.5)
    learned = np.full_like(raw,np.nan)
    weights = []
    for season in sorted(f.season.unique())[1:]:
        tr = np.flatnonzero(f.season<season)
        te = np.flatnonzero(f.season==season)
        assert f.date.iloc[tr].max()<f.date.iloc[te].min()
        def objective(scale):
            p = tilted(tr,scale)
            return -np.log(p[np.arange(len(tr)),target[tr]]).mean()
        fit = minimize_scalar(objective,bounds=(0,2),method="bounded")
        scale = min([0.,2.,fit.x],key=objective)
        learned[te] = tilted(te,scale)
        weights.append(dict(season=season,weight=scale))
    valid = np.flatnonzero(np.isfinite(learned[:,0]))
    weeks = f.date.dt.to_period("W-SUN").astype(str).to_numpy()
    scores = []
    for scope,indices,models in [("all",index,probs),("forward",valid,{**probs,"hybrid_fitted":learned})]:
        def loss(p):
            np.testing.assert_allclose(p[indices].sum(axis=1),1)
            return -np.log(p[indices,target[indices]])
        for key,p in models.items():
            val = loss(p)
            delta = val-loss(probs["constant"] if key in models_xg else raw)
            lo,hi = interval(delta,weeks[indices])
            scores.append(dict(scope=scope,model=key,n=len(indices),log_loss=val.mean(),
                               delta_reference=delta.mean(),low=lo,high=hi,vs_market=(val-loss(probs["market"])).mean()))
    metrics = pd.DataFrame(scores)
    metrics.to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(weights).to_csv(OUT/"fit_weights.csv",index=False)
    test_updates = updates.merge(f[KEYS],on=KEYS,validate="m:1")
    test_updates.to_csv(OUT/"updates.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    counts = []
    for name,mask in {
        "stable":test_updates.stable&test_updates.variance_multiplier.lt(1),
        "coach":test_updates.coach,
        "transfers":test_updates.transfers,
        "persistent":test_updates.persistent,
        "isolated_stable":test_updates.isolated&test_updates.variance_multiplier.lt(1),
    }.items():
        g = test_updates[mask]
        counts.append(dict(regime=name,n=len(g),mean_variance_multiplier=g.variance_multiplier.mean(),
                           constant_gain=g.constant_gain.mean(),adaptive_gain=g.adaptive_gain.mean(),
                           adaptive_state_constant_gain=g.adaptive_state_constant_gain.mean()))
    pd.DataFrame(counts).to_csv(OUT/"regimes.csv",index=False)
    data = f[KEYS+["outcome","home_xg","away_xg"]+[k+"_"+s+"_xg" for k in models_xg for s in ["home","away"]]].copy()
    for key,p in {**probs,"hybrid_fitted":learned}.items():
        data[[key+"_"+c for c in CLASSES]] = p
    data.to_csv(OUT/"predictions.csv",index=False)
    print(metrics.to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    evaluate(*run_filters(*context_history()))


if __name__=="__main__":
    main()
