"""Track persistent team-specific v12 errors relative to archived earlier prices."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from table_stakes import BASE, KEYS, MARKET, ROOT, evaluate

COLUMNS = [f"{stat}_{window}" for window in (21,120)
           for stat in ("strength","draw","venue_strength","venue_draw")]


def features(frame):
    rows = []
    histories = defaultdict(lambda:deque(maxlen=32))
    for day,batch in frame.groupby("date",sort=True):
        today = pd.Timestamp(day)

        def prior(key, half):
            entries = histories[key]
            if not entries:
                return np.zeros(2)
            w = np.array([2**(-(today-t).days/half) for t,_ in entries])
            return w @ np.array([v for _,v in entries])/(1+w.sum())

        for r in batch.itertuples():
            values = []
            for half in (21,120):
                for hvenue,avenue in [("all","all"),("home","away")]:
                    h = prior((r.league,r.home,hvenue),half)
                    a = prior((r.league,r.away,avenue),half)
                    values.extend([(h[0]-a[0])/.2,(h[1]+a[1])/.2])
            rows.append({**{k:getattr(r,k) for k in KEYS},**dict(zip(COLUMNS,values))})
        for r in batch.itertuples():
            price = np.array([getattr(r,k) for k in MARKET])
            model = np.array([getattr(r,k) for k in BASE])
            a,d,h = np.log(price/model)
            for club,venue,sign in [(r.home,"home",1),(r.away,"away",-1)]:
                observation = (today,[sign*(h-a),d-(a+h)/2])
                for scope in ("all",venue):
                    histories[(r.league,club,scope)].append(observation)
    return pd.DataFrame(rows)


def main():
    source = ROOT/"results/transfer_shock"
    history = pd.read_csv(ROOT/"data/market_state_history.csv")
    warm = pd.read_csv(source/"validation_predictions.csv").query("season == '2021-2022'")
    warm = warm.merge(history[KEYS+MARKET],on=KEYS,validate="1:1")
    frame = pd.concat([warm,pd.read_csv(source/"predictions.csv")],ignore_index=True)
    if frame.duplicated(KEYS).any() or frame[BASE+MARKET].isna().any().any():
        raise ValueError("Invalid archive")
    out = ROOT/"results/team_price_bias"
    out.mkdir(exist_ok=True)
    evaluate(features(frame),COLUMNS,history,out)


if __name__=="__main__":
    main()
