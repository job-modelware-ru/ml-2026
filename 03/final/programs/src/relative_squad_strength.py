"""Compare absolute lineup strength with deviations from each team's own baseline."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from advanced_experiment import goal_probabilities
from availability_projection import load_minutes
from dynamic_player_filter import appearance_history
from import_lineups import KEYS, ROOT
from market_implied_goals import inverse_market
from market_residual import interval
from player_market import load_rosters
from player_skill_dimensions import states, squad_aggregates
from table_stakes import CLASSES

OUT = ROOT / "results/relative_squad_strength"


def compare(frame):
    frame = frame.reset_index(drop=True)
    offsets = []
    for side in ["home","away"]:
        expected = frame[side+"_attack"]+frame[side+"_defense"]
        historical = frame[side+"_history_attack"]+frame[side+"_history_defense"]
        frame[side+"_expected"] = expected
        frame[side+"_historical"] = historical
        frame[side+"_delta"] = expected-historical
    for component in ["historical","delta"]:
        offsets.append(.06*(frame["home_"+component]-frame["away_"+component]))
    x = np.column_stack(offsets)
    target = frame.outcome.to_numpy(dtype=int)
    raw = frame[["base_"+c for c in CLASSES]].to_numpy()
    rates = np.array([[r["market_log_home_rate"],r["market_log_away_rate"]] for r in map(inverse_market,raw)])
    reference = goal_probabilities(*np.exp(rates).T)
    axis = np.array([-.5,0,.5])
    news = frame.away_loss.fillna(0)-frame.home_loss.fillna(0)
    intercept = np.log(raw)+news.to_numpy()[:,None]*axis

    def predict(indices, weights):
        delta = x[indices]@weights
        changed = goal_probabilities(*np.exp(rates[indices]+np.column_stack([delta,-delta])).T)
        return softmax(intercept[indices]+np.log(changed/reference[indices]),axis=1)

    index = np.arange(len(frame))
    fixed = {"news_only":[0,0],"absolute":[1,1],"historical":[1,0],
             "relative":[0,1],"mixed":[.5,1]}
    probs = {key:predict(index,value) for key,value in fixed.items()}
    old = pd.read_csv(ROOT/"results/player_skill_dimensions/matches.csv",parse_dates=["date"])
    aligned = frame[KEYS].merge(old[KEYS+["net_skill_"+c for c in CLASSES]],on=KEYS,validate="1:1")
    np.testing.assert_allclose(probs["absolute"],aligned[["net_skill_"+c for c in CLASSES]],atol=1e-10,rtol=0)
    for key in ["squads_news","v12","market"]:
        probs[key] = frame[[key+"_"+c for c in CLASSES]].to_numpy()
    modes = {"fit_historical":[0],"fit_relative":[1],"fit_both":[0,1]}
    learned = {mode:np.full_like(raw,np.nan) for mode in modes}
    tuning = []
    for season in sorted(frame.season.unique())[1:]:
        tr = np.flatnonzero(frame.season<season)
        te = np.flatnonzero(frame.season==season)
        assert frame.date.iloc[tr].max()<frame.date.iloc[te].min()
        for mode,cols in modes.items():
            def full(beta):
                result = np.zeros(2)
                result[cols] = beta
                return result
            def objective(beta):
                p = predict(tr,full(beta))
                return -np.log(p[np.arange(len(tr)),target[tr]]).mean()+.0001*np.sum(beta**2)/2
            opt = minimize(objective,np.zeros(len(cols)),method="L-BFGS-B",bounds=[(-4,4)]*len(cols),
                           options={"gtol":1e-8,"ftol":1e-13})
            if not opt.success:
                raise RuntimeError(opt.message)
            w = full(opt.x)
            learned[mode][te] = predict(te,w)
            tuning.append(dict(season=season,model=mode,historical_weight=w[0],relative_weight=w[1]))
    valid = np.flatnonzero(np.isfinite(learned["fit_both"][:,0]))
    weeks = frame.date.dt.to_period("W-SUN").astype(str).to_numpy()
    assert len(frame)==3198 and len(valid)==2132

    def loss(p, ix):
        np.testing.assert_allclose(p[ix].sum(axis=1),1)
        return -np.log(p[ix,target[ix]])

    metrics = []
    for scope,ix,models in [("all",index,probs),("forward",valid,{**probs,**learned})]:
        for name,p in models.items():
            val = loss(p,ix)
            diff = val-loss(probs["absolute"],ix)
            lo,hi = interval(diff,weeks[ix])
            market = val-loss(probs["market"],ix)
            mlo,mhi = interval(market,weeks[ix])
            metrics.append(dict(scope=scope,model=name,n=len(ix),log_loss=val.mean(),
                                vs_absolute=diff.mean(),low=lo,high=hi,vs_market=market.mean(),
                                market_low=mlo,market_high=mhi))
    summary = pd.DataFrame(metrics)
    summary.to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(tuning).to_csv(OUT/"fit_weights.csv",index=False)
    data = frame[KEYS+["outcome","home_expected","away_expected","home_historical","away_historical",
                     "home_delta","away_delta","home_history_available","away_history_available"]].copy()
    for name,p in {**probs,**learned}.items():
        data[[name+"_"+c for c in CLASSES]] = p
    data.to_csv(OUT/"predictions.csv",index=False)
    print(summary.to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fixtures,xi = load_rosters()
    archive = pd.read_csv(ROOT/"results/full_squad_strength/predictions.csv",parse_dates=["date"])
    cuts = {m.start_time-pd.Timedelta(days=1) for m in archive.date.dt.to_period("M")}
    ratings = states(fixtures,xi,appearance_history(fixtures),cuts)
    compare(squad_aggregates(fixtures,load_minutes(fixtures),archive,ratings,include_historical=True))


if __name__=="__main__":
    main()
