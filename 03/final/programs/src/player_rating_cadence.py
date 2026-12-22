"""Replay squad forecasts at different individual rating update frequencies."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.special import softmax

from advanced_experiment import goal_probabilities
from availability_projection import load_minutes
from dynamic_player_filter import appearance_history
from full_squad_strength import projected
from import_lineups import CACHE, KEYS, ROOT
from market_implied_goals import inverse_market
from market_residual import interval
from player_market import load_rosters
from player_skill_dimensions import states
from replacement_stints import fit_data
from table_stakes import CLASSES, MARKET

OUT = ROOT/"results/player_rating_cadence"
MODES = ["A",*"BCDE",*[k+"_no_red" for k in "BCDE"]]


def archive():
    original = pd.read_csv(ROOT/"results/full_squad_strength/predictions.csv",parse_dates=["date"])
    original["news_shift"] = original.away_loss.fillna(0)-original.home_loss.fillna(0)
    base = ["base_"+c for c in CLASSES]
    market = ["market_"+c for c in CLASSES]
    fields = KEYS+["outcome","news_shift"]+base+market
    later = pd.read_csv(ROOT/"results/standalone_score/predictions.csv",parse_dates=["date"])
    later = later[later.season.eq("2025-2026")].copy()
    later["outcome"] = 1+np.sign(later.home_goals-later.away_goals)
    later["news_shift"] = 0.
    later[base] = later[["joint_"+c for c in CLASSES]]
    later[market] = later[MARKET]
    f = pd.concat([original[fields],later[fields]],ignore_index=True)
    assert len(original)==3198 and len(later)==1066 and not f.duplicated(KEYS).any()
    previous = pd.read_csv(ROOT/"results/player_skill_dimensions/matches.csv",parse_dates=["date"])
    return f.merge(previous[KEYS+["net_skill_"+c for c in CLASSES]],on=KEYS,how="left",validate="1:1")


def cutoffs(day, season):
    month = day.to_period("M").start_time-pd.Timedelta(days=1)
    schedule = dict(B=pd.Timestamp(f"{season[:4]}-07-01"),C=month,
                    D=day-pd.Timedelta(days=day.dayofweek+1),E=day-pd.Timedelta(days=1))
    return {"A":month,**schedule,**{k+"_no_red":date for k,date in schedule.items()}}


def export_stints(dataset, fixtures):
    vocab,matrix,dates,values,coverage = dataset
    names = vocab.get_feature_names_out()
    ids = np.repeat(coverage.game_id.to_numpy(),coverage.stints)
    offsets = {int(game):0. for game in coverage.game_id}
    rows = []
    for i,game in enumerate(ids):
        a,b = matrix.indptr[i:i+2]
        cols, vals = matrix.indices[a:b],matrix.data[a:b]
        teams = [[int(names[j][7:]) for j,v in zip(cols,vals) if names[j].startswith("player_") and v*sign>0]
                 for sign in [1,-1]]
        duration = values[i,0]*90
        goals_h,goals_a,xg_h,xg_a = values[i,1:]*values[i,0]
        rows.append((game,dates[i],round(offsets[game],8),round(duration,8),
                     " ".join(map(str,teams[0]))," ".join(map(str,teams[1])),len(teams[0]),len(teams[1]),
                     round(goals_h),round(goals_a),xg_h,xg_a))
        offsets[game] += duration
    frame = pd.DataFrame(rows,columns=["game_id","date","start_minute","duration","home_ids","away_ids",
                                       "home_n","away_n","home_goals","away_goals","home_xg","away_xg"])
    counts = frame.groupby("game_id")[["home_goals","away_goals"]].sum()
    expected = fixtures.set_index("game_id")[counts.columns].loc[counts.index]
    np.testing.assert_array_equal(counts,expected)
    assert frame.duration.gt(0).all() and frame[["home_n","away_n"]].le(11).all().all()
    frame.to_csv(OUT/"stints.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    coverage = coverage.merge(fixtures[KEYS+["game_id"]],on=["game_id","date","league"],validate="1:1")
    coverage.to_csv(OUT/"fixture_audit.csv",index=False)
    print(coverage.groupby(["season","status"]).size().to_string(),flush=True)
    print("Stints",len(frame),"numeric imbalance",frame.home_n.ne(frame.away_n).sum(),flush=True)


def aggregate(fixtures, minutes, frame, ratings):
    history = defaultdict(lambda:deque(maxlen=8))
    pending = deque()
    membership = {}
    merged = fixtures.merge(frame,on=KEYS,how="left",validate="1:1")
    rows = []
    for day,batch in merged.groupby("date",sort=True):
        while pending and pending[0][0]<day-pd.Timedelta(days=1):
            played,club,apps = pending.popleft()
            history[club].append((played,apps))
            membership.update({p:club for p,m in apps.items() if m>0})
        if batch.outcome.notna().any():
            assert batch.season.nunique()==1
            cuts = cutoffs(day,batch.season.iloc[0])
            assert max(cuts.values())<day
            snap = pd.concat({k:ratings[k][cut] for k,cut in cuts.items()},axis=1)
        for r in batch.itertuples():
            row = {k:getattr(r,k) for k in KEYS}
            for side in ["home","away"]:
                club = getattr(r,side+"_club_id")
                if pd.notna(r.outcome):
                    shares = projected(history[club],club,membership,day)
                    strengths = np.asarray(list(shares.values()))@snap.loc[list(shares)].to_numpy()
                    row.update({name+"_"+side+"_strength":s for name,s in zip(MODES,strengths)})
                apps = minutes.get((r.game_id,club),{})
                if len(apps)>=11 and sum(apps.values())>=900:
                    pending.append((day,club,apps))
            if pd.notna(r.outcome):
                row.update({name+"_cutoff":cut for name,cut in cuts.items()})
                rows.append(row)
    result = frame.merge(pd.DataFrame(rows),on=KEYS,validate="1:1")
    assert len(result)==4264
    return result


def compare(f):
    base = f[["base_"+c for c in CLASSES]].to_numpy()
    rates = np.array([[r["market_log_home_rate"],r["market_log_away_rate"]] for r in map(inverse_market,base)])
    reference = goal_probabilities(*np.exp(rates).T)
    intercept = np.log(base)+f.news_shift.to_numpy()[:,None]*np.array([-.5,0,.5])
    for key in MODES:
        delta = .06*(f[key+"_home_strength"]-f[key+"_away_strength"]).to_numpy()
        p = goal_probabilities(*np.exp(rates+np.column_stack([delta,-delta])).T)
        p = softmax(intercept+np.log(p/reference),axis=1)
        f[[key+"_"+c for c in CLASSES]] = p
    common = f.season.lt("2025-2026")
    np.testing.assert_allclose(f.loc[common,["A_"+c for c in CLASSES]],
                               f.loc[common,["net_skill_"+c for c in CLASSES]],atol=1e-10,rtol=0)
    scores = []
    for scope,g in [("archive",f[common]),("2025-2026",f[~common])]:
        idx = np.arange(len(g)),g.outcome.to_numpy(dtype=int)
        weeks = g.date.dt.to_period("W-SUN").astype(str).to_numpy()
        def loss(k):
            p = g[[k+"_"+c for c in CLASSES]].to_numpy()
            np.testing.assert_allclose(p.sum(axis=1),1)
            return -np.log(p[idx])
        for key in [*MODES,"base","market"]:
            val = loss(key)
            d = val-loss("A")
            lo,hi = interval(d,weeks)
            dm = val-loss("market")
            ml,mh = interval(dm,weeks)
            scores.append(dict(scope=scope,model=key,n=len(g),log_loss=val.mean(),vs_A=d.mean(),low=lo,high=hi,
                               vs_market=dm.mean(),market_low=ml,market_high=mh))
    pd.DataFrame(scores).to_csv(OUT/"metrics.csv",index=False)
    f.drop(columns=["net_skill_"+c for c in CLASSES]).to_csv(OUT/"predictions.csv",index=False)
    print(pd.DataFrame(scores).to_string(index=False),flush=True)


def strength(snapshots):
    return {day:tab[["attack","defense"]].sum(axis=1) for day,tab in snapshots.items()}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fixtures,xi = load_rosters(include_2025_26=True)
    apps = appearance_history(fixtures)
    minutes = load_minutes(fixtures)
    f = archive()
    cuts = {name:set() for name in MODES}
    for r in f[["date","season"]].drop_duplicates().itertuples():
        for key,value in cutoffs(r.date,r.season).items():
            cuts[key].add(value)
    final = fixtures.date.max()+pd.Timedelta(days=1)
    directory = CACHE/"extension"
    fresh_data = fit_data(fixtures,xi,separate=True,shot_directory=directory,include_dismissals=True)
    export_stints(fresh_data,fixtures)
    fresh = states(fixtures,xi,apps,set.union(*(cuts[k] for k in "BCDE"))|{final},segments_data=fresh_data)
    snapshot = fresh[final].query("seen").drop(columns="seen")
    snapshot["cutoff"] = final
    snapshot.to_csv(OUT/"latest_ratings.csv")
    new = strength(fresh)
    del fresh,fresh_data
    no_red_data = fit_data(fixtures,xi,separate=True,shot_directory=directory)
    no_red_cuts = set.union(*(cuts[k+"_no_red"] for k in "BCDE"))
    no_red = strength(states(fixtures,xi,apps,no_red_cuts,segments_data=no_red_data))
    del no_red_data
    stale = strength(states(fixtures,xi,apps,cuts["A"]))

    ratings = {"A":stale,**dict.fromkeys("BCDE",new),**dict.fromkeys((k+"_no_red" for k in "BCDE"),no_red)}
    compare(aggregate(fixtures,minutes,f,ratings))


if __name__=="__main__":
    main()
