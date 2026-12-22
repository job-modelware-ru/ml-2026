"""Simulate league-table incentives and learn a previous-season correction to v12."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import Ridge
from experiment import ROOT, CLASSES
from import_lineups import KEYS
from market_residual import interval

FEATURES = [f"{side}_{race}_{step}" for side in ["home","away"]
            for race in ["title","top4","survival"] for step in ["draw","win"]]
BASE = ["transfer_"+c for c in CLASSES]
MARKET = ["early_market_p_"+c for c in CLASSES]


def simulate(frame, rating, rng):
    teams = sorted(set(frame.home) | set(frame.away))
    n = len(teams)
    team_id = {team:i for i,team in enumerate(teams)}
    remaining = {(i,j) for i in range(n) for j in range(n) if i != j}
    points = np.zeros(n)
    rows = []
    draws = 512
    for date, games in frame.groupby("date",sort=True):
        pairs = sorted(remaining)
        h,a = np.asarray(pairs).T
        strength = np.array([rating[t] for t in teams])
        diff = 0.4 + strength[h]-strength[a]
        prob = softmax(np.stack([-diff/2,np.full(len(diff),-.25),diff/2], axis=1),axis=1)
        u = rng.random((len(h),draws))
        home_win = u >= (1-prob[:,2,None])
        away_win = u < prob[:,0,None]
        tie = ~(home_win | away_win)
        hp,ap = 3*home_win+tie,3*away_win+tie
        table = np.repeat(points[:,None],draws,axis=1) + rng.random((n,draws))*.01
        np.add.at(table,h,hp)
        np.add.at(table,a,ap)
        changes = defaultdict(float)
        for r in games.itertuples():
            i,j = team_id[r.home],team_id[r.away]
            k = pairs.index((i,j))
            rest = table.copy()
            rest[i] -= hp[k]
            rest[j] -= ap[k]
            feat = []
            for side,opp in [(i,j),(j,i)]:
                chance = []
                for ours,theirs in [(0,3),(1,1),(3,0)]:
                    mark = rest[side]+ours
                    rank = 1+(rest>mark).sum(axis=0)-(rest[opp]>mark)+(rest[opp]+theirs>mark)
                    chance.append([(rank<=limit).mean() for limit in [1,4,n-3]])
                feat.extend(np.diff(chance,axis=0).T.ravel())
            rows.append({**{k:getattr(r,k) for k in KEYS},**dict(zip(FEATURES,feat)),
                         "games_left":sum(i in p for p in pairs)})
            remaining.remove((i,j))
            points[i] += 3 if r.home_goals>r.away_goals else int(r.home_goals==r.away_goals)
            points[j] += 3 if r.away_goals>r.home_goals else int(r.home_goals==r.away_goals)
            if r.past_close_p_H>0 and r.past_close_p_A>0:
                error = np.log(r.past_close_p_H/r.past_close_p_A)-diff[k]
                changes[r.home] += .22*error
                changes[r.away] -= .22*error
        for team,change in changes.items():
            rating[team] += change
    if remaining:
        raise ValueError("Incomplete round-robin season")
    return rows


def historical_features():
    source = ROOT/"results/transfer_shock"
    out = ROOT/"results/table_stakes"
    out.mkdir(exist_ok=True)
    games = pd.read_csv(ROOT/"data/enriched_matches.csv")
    history = pd.read_csv(ROOT/"data/market_state_history.csv")
    games = games[games.season<="2024-2025"].merge(history,on=KEYS,how="left",validate="1:1")
    rows = []
    rng = np.random.default_rng(20261206)
    for _,league in games.groupby("league"):
        rating = defaultdict(float)
        for _,season in league.groupby("season",sort=True):
            rows.extend(simulate(season,rating,rng))
    features = pd.DataFrame(rows)
    return features


def main():
    evaluate(historical_features(), FEATURES, pd.read_csv(ROOT/'data/market_state_history.csv'), ROOT/'results/table_stakes')


def evaluate(features, columns, history, out):
    source = ROOT/'results/transfer_shock'
    test = pd.read_csv(source/"predictions.csv").merge(features,on=KEYS,validate="1:1")
    warm = pd.read_csv(source/"validation_predictions.csv").query("season == '2021-2022'")
    warm = warm.merge(history[KEYS+MARKET],on=KEYS,validate="1:1").merge(features,on=KEYS,validate="1:1")
    if len(test)!=3198 or warm.empty:
        raise ValueError("Unexpected coverage")
    tests = []
    for season,batch in test.groupby("season"):
        train = pd.concat([warm,test[test.season<season]])
        if train.date.max()>=batch.date.min():
            raise ValueError("Training overlap")
        target = np.log(train[MARKET].to_numpy()/train[BASE].to_numpy())
        target -= target.mean(axis=1,keepdims=True)
        model = Ridge(alpha=30,fit_intercept=False).fit(train[columns],target)
        pred = softmax(np.log(batch[BASE])+model.predict(batch[columns]),axis=1)
        batch = batch.copy()
        batch[CLASSES] = pred
        tests.append(batch)
    data = pd.concat(tests)
    data.to_csv(out/"predictions.csv",index=False)
    rows = []
    for group,frame in [("all",data),*( [("last8",data[data.games_left<=8])] if "games_left" in data else [] ),*data.groupby("season")]:
        idx = np.arange(len(frame)),frame.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
        loss = -np.log(frame[CLASSES].to_numpy()[idx])
        for name,cols in [("v12",BASE),("market",MARKET)]:
            ref = -np.log(frame[cols].to_numpy()[idx])
            gap = loss-ref
            low,high = interval(gap,pd.to_datetime(frame.date).dt.to_period("W-SUN").astype(str).to_numpy())
            rows.append(dict(group=group,ref=name,n=len(frame),model=loss.mean(),reference=ref.mean(),
                             delta=gap.mean(),low=low,high=high))
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"metrics.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()


