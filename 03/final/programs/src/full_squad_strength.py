"""Use the expected strength of both squads in every archive match."""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from scipy.special import softmax

from availability_projection import load_minutes
from import_lineups import KEYS, ROOT
from market_residual import interval
from player_market import load_rosters
from replacement_stints import fit_data, fit_stint_ratings, OUT as STINTS
from table_stakes import CLASSES

OUT = ROOT / "results/full_squad_strength"


def projected(history, club, membership, day):
    # Recent playing time is the ex-ante projection. Ignore stale club rosters.
    recent = [(date,apps) for date,apps in history if day-pd.Timedelta(days=180)<=date<day-pd.Timedelta(days=1)]
    totals = defaultdict(float)
    for date,apps in recent:
        weight = 2 ** (-(day-date).days/28)
        for p,m in apps.items():
            if membership.get(p)==club and m>0:
                totals[p] += weight*min(90,m)
    total = sum(totals.values())
    return {p:11*w/total for p,w in totals.items()} if total else {}


def main():
    fx,xi = load_rosters()
    minutes = load_minutes(fx)
    vocab,matrix,dates,values,_ = fit_data(fx,xi)
    archive = pd.read_csv(ROOT/"results/player_strength_profiles/forecasts.csv",parse_dates=["date"])
    fx = fx.merge(archive,on=["date","home","away"],how="left",validate="1:1")
    weights = pd.read_csv(STINTS/"strength_calibration.csv",parse_dates=["valid_from"])
    history = defaultdict(lambda:deque(maxlen=8))
    membership = {}
    pending = deque()
    rows = []
    for month,batch in fx.groupby(fx.date.dt.to_period("M"),sort=True):
        cutoff = month.start_time-pd.Timedelta(days=1)
        if batch.outcome.notna().any():
            coef = weights.loc[weights.valid_from<=cutoff,["goal_weight","xg_weight"]].iloc[-1].to_numpy(float)
            ratings = {p:float(v@coef) for p,v in fit_stint_ratings(vocab,matrix,dates,values,cutoff).items()}
        for day,games in batch.groupby("date",sort=True):
            while pending and pending[0][0]<day-pd.Timedelta(days=1):
                date,club,apps = pending.popleft()
                history[club].append((date,apps))
                membership.update({p:club for p,m in apps.items() if m>0})
            for r in games.itertuples():
                row = {k:getattr(r,k) for k in KEYS}
                for side in ["home","away"]:
                    club = getattr(r,side+"_club_id")
                    if pd.notna(r.outcome):
                        shares = projected(history[club],club,membership,day)
                        if shares:
                            np.testing.assert_allclose(sum(shares.values()),11)
                        row[side+"_projected_players"] = len(shares)
                        row[side+"_strength"] = sum(w*ratings.get(p,0.) for p,w in shares.items())
                    apps = minutes.get((r.game_id,club),{})
                    if len(apps)>=11 and sum(apps.values())>=900:
                        pending.append((day,club,apps))
                if pd.notna(r.outcome):
                    rows.append(row)
    f = pd.DataFrame(rows).merge(archive,on=["date","home","away"],validate="1:1")
    assert len(f)==len(archive)==3198
    base = f[["base_"+c for c in CLASSES]].to_numpy()
    roster = f.home_strength-f.away_strength
    news = f.away_loss.fillna(0)-f.home_loss.fillna(0)
    for label,delta in [("squads",roster),("squads_news",roster+news)]:
        # Tilt both win probabilities symmetrically; normalisation also updates the draw.
        p = softmax(np.log(base)+delta.to_numpy()[:,None]*np.array([-.5,0,.5]),axis=1)
        np.testing.assert_allclose(p.sum(axis=1),1)
        f[[label+"_"+c for c in CLASSES]] = p
    idx = np.arange(len(f)),f.outcome.to_numpy(dtype=int)
    metrics = []
    for name in ["squads_news","squads","strength","base","v12","market"]:
        p = f[[name+"_"+c for c in CLASSES]].to_numpy()
        d = np.log(base[idx]/p[idx])
        lo,hi = interval(d,f.date.dt.to_period("W-SUN").astype(str).to_numpy())
        metrics.append(dict(model=name,n=len(f),changed=(abs(p-base).max(axis=1)>1e-10).sum(),
                            log_loss=-np.log(p[idx]).mean(),delta_base=d.mean(),low=lo,high=hi,
                            mean_abs_home_shift=abs(p[:,2]-base[:,2]).mean()))
    OUT.mkdir(exist_ok=True,parents=True)
    f.to_csv(OUT/"predictions.csv",index=False)
    m = pd.DataFrame(metrics)
    m.to_csv(OUT/"metrics.csv",index=False)
    print(m.to_string(index=False))
    print("teams without history",sum((f[s+"_projected_players"]==0).sum() for s in ["home","away"]))


if __name__=="__main__":
    main()
