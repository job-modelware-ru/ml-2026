"""Prospective monthly player forecasts with a diagonal state-space filter."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dated_squad import role_group
from full_squad_strength import projected
from import_lineups import CACHE, ROOT, digest
from market_residual import interval
from player_future_strength import snapshot
from player_market import load_rosters
from replacement_stints import fit_data, OUT as STINTS
from table_stakes import CLASSES

OUT = ROOT / "results/dynamic_player_filter"
ROLES = ["keeper", "defender", "midfield", "attack"]
PROFILE = ["latent", "age", "age_squared", "age_unknown", "usage", "goals90", "assists90",
           "switched", *ROLES, *["age_"+r for r in ROLES]]


MODELS = {"filter_only":["latent"], "profile_only":PROFILE[1:], "contextual":PROFILE}


def appearance_history(fixtures):
    ids = set(fixtures.game_id)
    columns = ["game_id","player_id","player_club_id","goals","assists","minutes_played"]
    chunks = pd.read_csv(CACHE/"appearances.csv.gz",usecols=columns,chunksize=250000)
    apps = pd.concat([c[c.game_id.isin(ids)] for c in chunks])
    chunks = pd.read_csv(CACHE/"game_lineups.csv.gz",usecols=["game_id","player_id","position"],chunksize=250000)
    pos = pd.concat([c[c.game_id.isin(ids)] for c in chunks])
    apps = apps.merge(pos,on=["game_id","player_id"],how="left",validate="1:1")
    apps = apps.merge(fixtures[["game_id","date","league"]],on="game_id",validate="m:1")
    return apps.sort_values("date")


class Filter:
    def __init__(self, names, ids, birth):
        self.ids = ids
        self.index = {p:i for i,p in enumerate(ids)}
        names = list(names)
        present = set(names)
        names.extend("player_"+str(p) for p in ids if "player_"+str(p) not in present)
        by_name = {k:i for i,k in enumerate(names)}
        self.columns = np.array([by_name["player_"+str(p)] for p in ids])
        self.mean = np.zeros(len(names))
        self.var = np.full(len(names),.18**2)
        self.var[np.flatnonzero([k.startswith("venue_") for k in names])] = .005
        self.birth = pd.DatetimeIndex(birth)
        self.role = np.full(len(ids),"",dtype=object)
        self.league = np.full(len(ids),"",dtype=object)
        self.switched = np.full(len(ids),np.datetime64("1900-01-01"),dtype="datetime64[D]")
        self.usage = np.zeros((len(ids),3))
        self.seen = np.zeros(len(ids),bool)
        self.previous = None
        self.noise = np.array([.08**2 if k.startswith("player_") else .03**2 for k in names])
        self.active = np.array([not k.startswith("player_") for k in names])

    def advance(self, day):
        if self.previous is not None:
            days = (day-self.previous).days
            assert days>=0
            self.var += days/365.25*self.noise*self.active
            self.usage *= 2**(-days/180)
        self.previous = day

    def record(self, apps, day):
        idx = np.array([self.index[p] for p in apps.player_id])
        leagues = apps.league.to_numpy()
        changed = (self.league[idx]!="") & (self.league[idx]!=leagues)
        self.switched[idx[changed]] = day.to_datetime64()
        cols = self.columns[idx[changed]]
        self.var[cols] += .10**2
        self.league[idx] = leagues
        valid = apps.position.notna().to_numpy()
        self.role[idx[valid]] = apps.position[valid].map(role_group)
        self.seen[idx] = True
        observed = apps[["minutes_played","goals","assists"]].fillna(0).to_numpy(copy=True)
        observed[:,0] = observed[:,0].clip(0,90)
        self.usage[idx] += observed
        present = self.columns[idx]
        self.active[present] = True

    def observe(self, indices, design, duration, target):
        self.active[indices] = True
        prior = self.var[indices]
        vc = prior*design
        noise = 1.3/duration
        denom = noise + design@vc
        gain = vc/denom
        self.mean[indices] += gain*(target-design@self.mean[indices])
        self.var[indices] = prior-gain*vc

    def frame(self, day):
        age = np.asarray((day-self.birth).days/365.25,dtype=float)
        centered = (np.nan_to_num(age,nan=26.)-26).clip(-12,16)/10
        mins,g,a = self.usage.T
        f = pd.DataFrame(dict(player_id=self.ids,latent=self.mean[self.columns],
                              latent_sd=np.sqrt(self.var[self.columns]),
                              age=centered,age_squared=centered**2,age_unknown=~np.isfinite(age),
                              usage=np.log1p(mins/90),goals90=90*g/(mins+450),assists90=90*a/(mins+450),
                              switched=(np.datetime64(day.date())-self.switched).astype(int)<365,
                              minutes_discounted=mins,seen=self.seen,role=self.role))
        for r in ROLES:
            f[r] = f.role==r
            f["age_"+r] = f[r]*centered
        return f


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    fx,xi = load_rosters()
    vocab,x,dates,v,coverage = fit_data(fx,xi)
    apps = appearance_history(fx)
    names = vocab.get_feature_names_out()
    player_cols = np.flatnonzero([k.startswith("player_") for k in names])
    pids = np.array([int(names[c][7:]) for c in player_cols])
    ids = np.union1d(pids,apps.player_id.unique())
    bio = CACHE/"dynamic_players.csv.gz"
    if digest(bio)!="d22e407981d5b51a79bf8ff59835729f3526f7dc3495a6d8ed2f852ed2e86403":
        raise ValueError("Unexpected player metadata archive")
    birth = pd.read_csv(bio,usecols=["player_id","name","date_of_birth"],parse_dates=["date_of_birth"]).set_index("player_id")
    filt = Filter(names,ids,birth.date_of_birth.reindex(ids))
    by_day = dict(tuple(apps[apps.minutes_played>0].groupby("date")))
    # Each accepted match contributes its contiguous reconstructed stints.
    np.testing.assert_array_equal(dates,np.repeat(coverage.date.to_numpy(),coverage.stints))
    segments = pd.Series(np.arange(len(dates))).groupby(dates).indices
    archive = pd.read_csv(ROOT/"results/full_squad_strength/predictions.csv",parse_dates=["date"])
    test = pd.read_csv(STINTS/"strength_validation.csv")
    # Restore the initial calibration year, before the first individual test fold.
    first_cut,end = pd.Timestamp("2020-08-15"),pd.Timestamp("2021-07-01")
    past = snapshot(x,v,dates,dates<first_cut,first_cut,player_cols,pids)
    following = snapshot(x,v,dates,(dates>=first_cut)&(dates<end),end,player_cols,pids)
    initial = past[past.minutes>=900].merge(following[following.minutes>=900],on="player_id",suffixes=("","_following"))
    initial["target"] = (initial.goals_following+initial.xg_following)/2
    initial["year"] = 2020
    labels = pd.concat([initial,test],ignore_index=True)
    season_cuts = {pd.Timestamp(f"{year}-07-01") if year>2020 else first_cut:year for year in range(2020,2025)}
    month_cuts = {m.start_time-pd.Timedelta(days=1):m for m in archive.date.dt.to_period("M").unique()}
    last = fx.date.max()+pd.Timedelta(days=1)
    ticks = sorted(set(by_day)|set(segments)|set(month_cuts)|set(season_cuts)|{last})
    history,forecasts,monthly = [],[],{}
    models = {}
    trajectory = []
    for day in ticks:
        filt.advance(day)
        if day in season_cuts or day in month_cuts or day==last:
            frame = filt.frame(day)
            if day in season_cuts:
                year = season_cuts[day]
                current = labels[labels.year==year][["player_id","target","year","forecast"]].merge(
                    frame,on="player_id",validate="1:1")
                if history:
                    tr = pd.concat(history)
                    assert tr.year.max()<year
                    for key,cols in MODELS.items():
                        model = make_pipeline(StandardScaler(),Ridge(alpha=100))
                        models[key] = model.fit(tr[cols],tr.target)
                        current[key] = model.predict(current[cols])
                    forecasts.append(current.copy())
                history.append(current)
            if day in month_cuts or day==last:
                if not models:
                    raise ValueError("No previous season calibration")
                for key,cols in MODELS.items():
                    frame[key] = models[key].predict(frame[cols])
                frame["date"] = day
                monthly[day] = frame.set_index("player_id")[["filter_only","contextual"]]
                trajectory.append(frame.loc[frame.seen,["player_id","date","role","minutes_discounted","age_unknown","switched","latent","latent_sd","filter_only","contextual"]])
        # Every snapshot above precedes same-day observations.
        if day in by_day:
            filt.record(by_day[day],day)
        for t in segments.get(day,[]):
            a,b = x.indptr[t:t+2]
            filt.observe(x.indices[a:b],x.data[a:b],v[t,0],.25*v[t,1]+.75*v[t,2])
    indiv = pd.concat(forecasts)
    assert len(indiv)==len(test)==2373 and not indiv.duplicated(["year","player_id"]).any()
    cols = ["year","player_id","latent","latent_sd","target","forecast","filter_only","profile_only","contextual"]
    indiv[cols].to_csv(OUT/"player_validation.csv",index=False)
    scores = []
    for k in ["forecast",*MODELS]:
        scores.append(dict(model=k,n=len(indiv),spearman=spearmanr(indiv[k],indiv.target).statistic,
                           rmse=np.sqrt(np.mean((indiv[k]-indiv.target)**2))))
    pd.DataFrame(scores).to_csv(OUT/"player_metrics.csv",index=False)
    print(scores)
    latest = trajectory[-1].merge(birth[["name"]],left_on="player_id",right_index=True,how="left",validate="1:1")
    latest.to_csv(OUT/"latest.csv",index=False)
    pd.concat(trajectory).to_csv(OUT/"ratings.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    match_test(fx,apps,archive,monthly)


def match_test(fx,apps,archive,monthly):
    hist,membership,pending = defaultdict(lambda:deque(maxlen=8)),{},deque()
    minute_map = {(game,club):dict(zip(g.player_id,g.minutes_played)) for (game,club),g in apps.groupby(["game_id","player_club_id"])}
    fixtures = fx.merge(archive[["date","home","away"]].assign(evaluate=True),on=["date","home","away"],how="left",validate="1:1")
    rows = []
    for day,games in fixtures.groupby("date",sort=True):
        while pending and pending[0][0]<day-pd.Timedelta(days=1):
            date,club,mins = pending.popleft()
            hist[club].append((date,mins))
            membership.update({p:club for p,m in mins.items() if m>0})
        if games.evaluate.notna().any():
            cutoff = day.to_period("M").start_time-pd.Timedelta(days=1)
            ratings = monthly[cutoff]
        for r in games.itertuples():
            shifts = np.zeros(2)
            counts = []
            for sign,club in [(1,r.home_club_id),(-1,r.away_club_id)]:
                if pd.notna(r.evaluate):
                    shares = projected(hist[club],club,membership,day)
                    counts.append(len(shares))
                    if shares:
                        shifts += sign*np.array(list(shares.values()))@ratings.loc[list(shares)].to_numpy()
                mins = minute_map.get((r.game_id,club),{})
                if len(mins)>=11 and sum(mins.values())>=900:
                    pending.append((day,club,mins))
            if pd.notna(r.evaluate):
                rows.append(dict(date=day,home=r.home,away=r.away,filter_diff=shifts[0],context_diff=shifts[1],
                                 h_count=counts[0],a_count=counts[1]))
    f = archive.merge(pd.DataFrame(rows),on=["date","home","away"],validate="1:1")
    assert len(f)==3198
    np.testing.assert_array_equal(f.h_count,f.home_projected_players)
    np.testing.assert_array_equal(f.a_count,f.away_projected_players)
    news = f.away_loss.fillna(0)-f.home_loss.fillna(0)
    base = f[["base_"+c for c in CLASSES]].to_numpy()
    idx = np.arange(len(f)),f.outcome.to_numpy(dtype=int)
    weeks = f.date.dt.to_period("W-SUN").astype(str).to_numpy()
    metrics = []
    def loss(k):
        return -np.log(f[[k+"_"+c for c in CLASSES]].to_numpy()[idx])
    for key,col in [("filter_only","filter_diff"),("contextual","context_diff")]:
        p = softmax(np.log(base)+(f[col]+news).to_numpy()[:,None]*np.array([-.5,0,.5]),axis=1)
        np.testing.assert_allclose(p.sum(axis=1),1)
        f[[key+"_"+c for c in CLASSES]] = p
    for key in ["contextual","filter_only","squads_news","v12","market"]:
        d = loss(key)-loss("squads_news")
        lo,hi = interval(d,weeks)
        metrics.append(dict(model=key,n=len(f),log_loss=loss(key).mean(),delta_current=d.mean(),low=lo,high=hi))
    pd.DataFrame(metrics).to_csv(OUT/"match_metrics.csv",index=False)
    f.to_csv(OUT/"matches.csv",index=False)
    print(metrics)


if __name__=="__main__":
    run()
