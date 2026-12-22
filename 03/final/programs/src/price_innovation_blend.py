"""Diagnostic: can the two independent models compensate for each other's errors?"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from price_innovation import OUT, ROOT, KEYS, CLASSES, MARKET, interval


def main():
    a = pd.read_csv(OUT/"predictions.csv")
    b = pd.read_csv(ROOT/"results/standalone_score/predictions.csv")
    cols = ["joint_"+c for c in CLASSES]
    f = a.merge(b[KEYS+cols],on=KEYS,validate="1:1")
    past = f.season<"2025-2026"
    y = (1+np.sign(f.home_goals-f.away_goals)).to_numpy(dtype=int)
    def loss(w):
        p = w*f[CLASSES].to_numpy()+(1-w)*f[cols].to_numpy()
        return -np.log(p[np.arange(len(f)),y])
    w = min([0.,1.,minimize_scalar(lambda v:loss(v)[past].mean(),bounds=(0,1),method="bounded").x],
            key=lambda v:loss(v)[past].mean())
    market = -np.log(f[MARKET].to_numpy()[np.arange(len(f)),y])
    gap = (loss(w)-market)[~past]
    low,high = interval(gap,pd.to_datetime(f.loc[~past,"date"]).dt.to_period("W-SUN").astype(str).to_numpy())
    summary = pd.DataFrame([dict(weight=w,loss=loss(w)[~past].mean(),market=market[~past].mean(),
                                 delta=gap.mean(),low=low,high=high)])
    summary.to_csv(OUT/"exploratory_blend.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
