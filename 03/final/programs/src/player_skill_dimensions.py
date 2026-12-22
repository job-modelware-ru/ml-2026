"""Dynamic offensive and defensive player states with matched match forecasts."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.special import softmax

from availability_projection import load_minutes
from dynamic_player_filter import Filter, appearance_history
from full_squad_strength import projected
from import_lineups import CACHE, KEYS, ROOT
from market_implied_goals import inverse_market
from market_residual import interval
from player_market import load_rosters
from replacement_stints import fit_data
from advanced_experiment import goal_probabilities
from table_stakes import CLASSES

OUT = ROOT / "results/player_skill_dimensions"


def states(fixtures, xi, apps, cuts, *, segments_data=None):
    if segments_data is None:
        segments_data = fit_data(fixtures, xi, separate=True)
    vocab, x, dates, values, coverage = segments_data
    names = vocab.get_feature_names_out()
    ids = np.array([int(key[7:]) for key in names if key.startswith("player_")])
    ids = np.union1d(ids, apps.player_id.unique())
    filt = Filter(names, ids, [pd.NaT]*len(ids))
    # Each original column has an attack copy and a defensive copy.
    width = len(filt.mean)
    filt.mean = np.tile(filt.mean,2)
    filt.var = np.tile(filt.var/2,2)
    filt.noise = np.tile(filt.noise/2,2)
    filt.active = np.tile(filt.active,2)
    intercept = np.array([name.startswith("venue_") for name in names])
    venue_cols = np.flatnonzero(intercept)
    filt.mean[venue_cols] = .145
    filt.mean[venue_cols+width] = .115
    manpower = np.array([name.startswith("manpower_") for name in names])
    manpower_cols = np.flatnonzero(manpower)
    filt.mean[manpower_cols] = .22
    starts = dict(tuple(apps[apps.minutes_played>0].groupby("date")))
    segments = pd.Series(np.arange(len(dates))).groupby(dates).indices
    np.testing.assert_array_equal(dates,np.repeat(coverage.date.to_numpy(),coverage.stints))
    result = {}
    for day in sorted(set(starts)|set(segments)|cuts):
        filt.advance(day)
        p = filt.columns
        if day in cuts:
            result[day] = pd.DataFrame(dict(player_id=ids, attack=filt.mean[p],
                defense=filt.mean[p+width], attack_sd=np.sqrt(filt.var[p]),
                defense_sd=np.sqrt(filt.var[p+width]), seen=filt.seen)).set_index("player_id")
        if day in starts:
            # Mirror the change to active flags and league-transfer variance.
            oldvar = filt.var[p].copy()
            filt.record(starts[day],day)
            shock = (filt.var[p]-oldvar)/2
            filt.var[p] = oldvar+shock
            filt.var[p+width] += shock
            filt.active[p+width] = filt.active[p]
        for j in segments.get(day,[]):
            a,b = x.indptr[j:j+2]
            cols, weights = x.indices[a:b],x.data[a:b]
            venue = intercept[cols]
            imbalance = manpower[cols]
            for side,sign in enumerate([1,-1]):
                defensive = weights*sign<0
                ix = cols + width*np.where(imbalance,0,np.where(venue,side,defensive))
                z = np.where(venue,weights,sign*weights)
                target = .25*values[j,1+side]+.75*values[j,3+side]
                # Filter.observe uses noise 1.3/duration. Doubling exposure halves it.
                filt.observe(ix,z,2*values[j,0],target)
    return result


def historical_shares(history, day):
    recent = [apps for date,apps in history if day-pd.Timedelta(days=365)<=date<day-pd.Timedelta(days=1)]
    if len(recent)<8:
        return {}
    totals = defaultdict(float)
    for apps in recent:
        total = sum(np.clip(m,0,90) for m in apps.values())
        for player,minutes in apps.items():
            if minutes>0:
                totals[player] += 11*min(90,minutes)/(len(recent)*total)
    return dict(totals)


def squad_aggregates(fixtures, minutes, archive, ratings, *, include_historical=False):
    history = defaultdict(lambda:deque(maxlen=24 if include_historical else 8))
    pending = deque()
    membership = {}
    wanted = fixtures.merge(archive[KEYS].assign(eval=True),on=KEYS,how="left",validate="1:1")
    rows = []
    for day,batch in wanted.groupby("date",sort=True):
        while pending and pending[0][0]<day-pd.Timedelta(days=1):
            date,club,apps = pending.popleft()
            history[club].append((date,apps))
            membership.update({p:club for p,m in apps.items() if m>0})
        if batch["eval"].notna().any():
            cutoff = day.to_period("M").start_time-pd.Timedelta(days=1)
            rating = ratings[cutoff][["attack","defense"]]
        for match in batch.itertuples():
            row = {k:getattr(match,k) for k in KEYS}
            for side in ["home","away"]:
                club = getattr(match,side+"_club_id")
                if pd.notna(match.eval):
                    shares = projected(list(history[club])[-8:],club,membership,day)
                    view = rating.loc[list(shares)].to_numpy()
                    row[side+"_attack"],row[side+"_defense"] = np.asarray(list(shares.values()))@view
                    row[side+"_count"] = len(shares)
                    if include_historical:
                        typical = historical_shares(history[club],day)
                        if len(typical) and shares:
                            level = np.asarray(list(typical.values())) @ rating.loc[list(typical)].to_numpy()
                        else:
                            level = [row[side+"_attack"],row[side+"_defense"]]
                        row[side+"_history_attack"],row[side+"_history_defense"] = level
                        row[side+"_history_available"] = bool(typical and shares)
                apps = minutes.get((match.game_id,club),{})
                if len(apps)>=11 and sum(apps.values())>=900:
                    pending.append((day,club,apps))
            if pd.notna(match.eval):
                rows.append(row)
    f = archive.merge(pd.DataFrame(rows),on=KEYS,validate="1:1")
    assert len(f)==len(archive)==3198
    for side in ["home","away"]:
        np.testing.assert_array_equal(f[side+"_count"],f[side+"_projected_players"])
    return f


def compare(fixtures, minutes, archive, ratings):
    f = squad_aggregates(fixtures, minutes, archive, ratings)
    h = .12*(f.home_attack-f.away_defense)
    a = .12*(f.away_attack-f.home_defense)
    news = f.away_loss.fillna(0)-f.home_loss.fillna(0)
    base = f[["base_"+c for c in CLASSES]].to_numpy()
    rates = pd.DataFrame([inverse_market(p) for p in base])
    rates = rates[["market_log_home_rate","market_log_away_rate"]].to_numpy()
    offsets = np.column_stack([h,a])
    one = (offsets[:,0]-offsets[:,1])/2
    reference = goal_probabilities(*np.exp(rates).T)
    for name, shift in [("separate",offsets),("net",np.column_stack([one,-one]))]:
        new = goal_probabilities(*np.exp(rates+shift).T)
        p = softmax(np.log(base)+np.log(new/reference)+news.to_numpy()[:,None]*np.array([-.5,0,.5]),axis=1)
        np.testing.assert_allclose(p.sum(axis=1),1)
        f[[name+"_skill_"+c for c in CLASSES]] = p
    idx = np.arange(len(f)),f.outcome.to_numpy(dtype=int)
    weeks = f.date.dt.to_period("W-SUN").astype(str).to_numpy()
    def losses(name):
        return -np.log(f[[name+"_"+c for c in CLASSES]].to_numpy()[idx])
    rows = []
    for name in ["separate_skill","net_skill","squads_news","v12","market"]:
        scores = losses(name)
        d = scores-losses("squads_news")
        lo,hi = interval(d,weeks)
        rows.append(dict(model=name,n=len(f),log_loss=scores.mean(),delta_current=d.mean(),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(OUT/"match_metrics.csv",index=False)
    cols = KEYS+["outcome","home_attack","home_defense","away_attack","away_defense"]
    cols += [k+"_"+c for k in ["separate_skill","net_skill","squads_news","market"] for c in CLASSES]
    f[cols].to_csv(OUT/"matches.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fixtures,xi = load_rosters()
    apps = appearance_history(fixtures)
    minute_map = load_minutes(fixtures)
    archive = pd.read_csv(ROOT/"results/full_squad_strength/predictions.csv",parse_dates=["date"])
    final = fixtures.date.max()+pd.Timedelta(days=1)
    cuts = {m.start_time-pd.Timedelta(days=1) for m in archive.date.dt.to_period("M")}|{final}
    ratings = states(fixtures,xi,apps,cuts)
    latest = ratings[final].query("seen").drop(columns="seen")
    latest.to_csv(OUT/"attack_defense.csv")
    compare(fixtures,minute_map,archive,ratings)


if __name__=="__main__":
    main()
