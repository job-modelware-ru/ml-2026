"""Use earlier matches' opening-to-closing price revisions as team-level signals."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from table_stakes import CLASSES, KEYS, MARKET, ROOT, evaluate

CLOSE = ["past_close_p_" + label for label in CLASSES]
COLUMNS = [f"{name}_{window}" for window in (14, 90)
           for name in ("relative_strength", "draw_tendency")]


def features(history):
    records = []
    for _, league in history.groupby("league"):
        past = defaultdict(lambda: deque(maxlen=32))
        for day, batch in league.groupby("date", sort=True):
            today = pd.Timestamp(day)

            def estimate(team, window):
                obs = past[team]
                if not obs:
                    return np.zeros(2)
                weights = np.array([2 ** (-(today-date).days/window) for date, _ in obs])
                values = np.array([value for _, value in obs])
                return weights @ values / (1 + weights.sum())

            for row in batch.itertuples():
                values = []
                for window in (14, 90):
                    home = estimate(row.home, window)
                    away = estimate(row.away, window)
                    values.extend([(home[0]-away[0])/0.1, (home[1]+away[1])/0.1])
                records.append({**{k:getattr(row,k) for k in KEYS}, **dict(zip(COLUMNS,values))})
            for row in batch.itertuples():
                if row.closing_fallback_to_early:
                    continue
                early = np.array([getattr(row,c) for c in MARKET])
                close = np.array([getattr(row,c) for c in CLOSE])
                if not (np.isfinite(early).all() and np.isfinite(close).all()
                        and (early>0).all() and (close>0).all()):
                    continue
                a,d,h = np.log(close/early)
                strength, draw = h-a, d-(a+h)/2
                past[row.home].append((today,[strength,draw]))
                past[row.away].append((today,[-strength,draw]))
    return pd.DataFrame(records)


def main():
    history = pd.read_csv(ROOT/"data/market_state_history.csv")
    out = ROOT/"results/lagged_price_revision"
    out.mkdir(exist_ok=True)
    evaluate(features(history), COLUMNS, history, out)


if __name__=="__main__":
    main()
