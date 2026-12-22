"""Average 1X2 forecasts over complete historical lineup templates."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.special import softmax

from advanced_experiment import goal_probabilities
from availability_projection import load_minutes
from dynamic_player_filter import appearance_history
from import_lineups import KEYS, ROOT
from market_implied_goals import inverse_market
from market_residual import interval
from player_market import load_rosters
from player_skill_dimensions import states
from table_stakes import CLASSES

OUT = ROOT / "results/lineup_scenarios"
DRAWS = 1000


def templates(history, club, membership, day, ratings, fallback, max_age):
    strength,weights,lineups = [],[],set()
    for date,starters,minutes in history:
        if not day-pd.Timedelta(days=max_age)<=date<day-pd.Timedelta(days=1):
            continue
        played = {p:min(m,90) for p,m in minutes.items() if m>0}
        if len(set(starters))!=11 or not set(starters)<=played.keys():
            continue
        if any(membership.get(p)!=club for p in played):
            continue
        exposure = np.array(list(played.values()),dtype=float)
        exposure *= 11/exposure.sum()
        strength.append(float(exposure @ ratings.loc[list(played)].to_numpy()))
        weights.append(2**(-(day-date).days/28))
        lineups.add(frozenset(starters))
    if not weights:
        return np.array([fallback]),np.ones(1),0,lineups
    probs = np.asarray(weights)/sum(weights)
    return np.asarray(strength),probs,len(weights),lineups


def forecast(base, rates, home, away, news):
    half_shift = .06*(home-away)
    p = goal_probabilities(*np.exp(rates+np.column_stack([half_shift,-half_shift])).T)
    ref = goal_probabilities(*np.exp(rates))[0]
    return softmax(np.log(base)+np.log(p/ref)+news*np.array([-.5,0,.5]),axis=1)


def run(fixtures, xi, minutes, matches, snapshots, *, window=8, max_age=180):
    history = defaultdict(lambda:deque(maxlen=window))
    pending = deque()
    membership = {}
    wanted = fixtures.merge(matches,on=KEYS,how="left",validate="1:1")
    rng = np.random.default_rng(42)
    rows = []
    for day,batch in wanted.groupby("date",sort=True):
        while pending and pending[0][0]<day-pd.Timedelta(days=1):
            date,club,starters,apps = pending.popleft()
            history[club].append((date,starters,apps))
            membership.update({p:club for p,m in apps.items() if m>0})
        if batch.outcome.notna().any():
            cutoff = day.to_period("M").start_time-pd.Timedelta(days=1)
            rating = snapshots[cutoff][["attack","defense"]].sum(axis=1)
        for match in batch.itertuples():
            evaluate = pd.notna(match.outcome)
            distributions,actual = [],[]
            for side in ["home","away"]:
                club = getattr(match,side+"_club_id")
                starters = xi.get((match.game_id,club),())
                if evaluate:
                    distributions.append(templates(history[club],club,membership,day,rating,
                                                  getattr(match,side+"_expected"),max_age))
                    actual.append(frozenset(starters))
                apps = minutes.get((match.game_id,club),{})
                if len(apps)>=11 and sum(apps.values())>=900:
                    pending.append((day,club,starters,apps))
            if not evaluate:
                continue
            (h,wh,nh,home_lineups),(a,wa,na,away_lineups) = distributions
            joint = np.outer(wh,wa).ravel()
            raw_h,raw_a = np.repeat(h,len(a)),np.tile(a,len(h))
            expected_h,expected_a = match.home_expected,match.away_expected
            mean_h,mean_a = wh@h,wa@a
            h_aligned = raw_h-mean_h+expected_h
            a_aligned = raw_a-mean_a+expected_a
            base = np.array([getattr(match,"base_"+c) for c in CLASSES])
            inferred = inverse_market(base)
            rates = np.array([inferred["market_log_home_rate"],inferred["market_log_away_rate"]])
            aligned = forecast(base,rates,h_aligned,a_aligned,match.news_shift)
            raw = forecast(base,rates,raw_h,raw_a,match.news_shift)
            point = forecast(base,rates,np.array([expected_h]),np.array([expected_a]),match.news_shift)[0]
            template_point = forecast(base,rates,np.array([mean_h]),np.array([mean_a]),match.news_shift)[0]
            reference = np.array([getattr(match,"absolute_"+c) for c in CLASSES])
            np.testing.assert_allclose(point,reference,atol=1e-10,rtol=0)
            sampled = rng.multinomial(DRAWS,joint)/DRAWS
            exact = joint @ aligned
            row = {k:getattr(match,k) for k in KEYS}
            row.update(outcome=int(match.outcome),home_templates=nh,away_templates=na,pairs=len(joint),
                       home_mean_shift=mean_h-expected_h,away_mean_shift=mean_a-expected_a,
                       home_xi_covered=actual[0] in home_lineups,away_xi_covered=actual[1] in away_lineups,
                       home_win_min=aligned[:,2].min(),home_win_max=aligned[:,2].max(),
                       home_win_sd=np.sqrt(joint@(aligned[:,2]-exact[2])**2))
            models = dict(point=point,scenario_1000=sampled@aligned,scenario_exact=exact,
                          template_exact=joint@raw,template_point=template_point)
            for name in ["v12","market"]:
                models[name] = np.array([getattr(match,name+"_"+c) for c in CLASSES])
            for label,p in models.items():
                row.update({label+"_"+c:v for c,v in zip(CLASSES,p)})
            rows.append(row)
    result = pd.DataFrame(rows)
    assert len(result)==len(matches)==3198
    return result


def summarize(result, broad):
    idx = np.arange(len(result)),result.outcome.to_numpy(dtype=int)
    weeks = result.date.dt.to_period("W-SUN").astype(str).to_numpy()
    scores = []
    def evaluate(label):
        p = result[[label+"_"+c for c in CLASSES]].to_numpy()
        np.testing.assert_allclose(p.sum(1),1)
        return p,-np.log(p[idx])
    p0,l0 = evaluate("point")
    _,lm = evaluate("market")
    pd.testing.assert_frame_equal(result[KEYS],broad[KEYS])
    for c in CLASSES:
        result["wide_exact_"+c] = broad["scenario_exact_"+c]
    for field in ["home_templates","away_templates","pairs","home_xi_covered","away_xi_covered","home_win_sd"]:
        result["wide_"+field] = broad[field]
    for label in ["point","scenario_1000","scenario_exact","template_point","template_exact","wide_exact","v12","market"]:
        p,loss = evaluate(label)
        d = loss-l0
        lo,hi = interval(d,weeks)
        scores.append(dict(model=label,n=len(result),log_loss=loss.mean(),delta_point=d.mean(),
                           low=lo,high=hi,vs_market=(loss-lm).mean(),
                           home_mean_abs_shift=abs(p[:,2]-p0[:,2]).mean()))
    metrics = pd.DataFrame(scores)
    metrics.to_csv(OUT/"metrics.csv",index=False)
    result.to_csv(OUT/"predictions.csv",index=False)
    print(metrics.to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fx,xi = load_rosters()
    matches = pd.read_csv(ROOT/"results/relative_squad_strength/predictions.csv",parse_dates=["date"])
    base = pd.read_csv(ROOT/"results/full_squad_strength/predictions.csv",parse_dates=["date"])
    base["news_shift"] = base.away_loss.fillna(0)-base.home_loss.fillna(0)
    matches = matches.merge(base[KEYS+["news_shift"]+["base_"+c for c in CLASSES]],
                            on=KEYS,validate="1:1")
    cuts = {m.start_time-pd.Timedelta(days=1) for m in matches.date.dt.to_period("M")}
    snapshots = states(fx,xi,appearance_history(fx),cuts)
    args = fx,xi,load_minutes(fx),matches,snapshots
    summarize(run(*args),run(*args,window=32,max_age=365))


if __name__=="__main__":
    main()
