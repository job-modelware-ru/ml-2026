"""Secondary full-context comparison using the shorter shared feature archive."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from joint_feature_model import assemble,train,OUT,KEYS,CLASSES,ROOT,MARKET,BASE,interval
from shot_surprise import FEATURES as SHOTS
from table_stakes import FEATURES as STAKES
from european_minutes import FORM,LOAD


def main():
    data,groups = assemble()
    extra = {"shot_surprise":SHOTS,"table_stakes":STAKES+["games_left"],
             "european_minutes/full":FORM+LOAD+["recent_europe"],
             "tactical_workload":[f"{k}_{s}" for k in ["diff","mean"] for s in
                                  ["new_manager","formation_stability","games_8d","games_21d","rest"]]}
    for path,cols in extra.items():
        new = pd.read_csv(ROOT/"results"/path/"predictions.csv",parse_dates=["date"],usecols=KEYS+cols)
        data = data.merge(new,on=KEYS,how="left",validate="1:1")
    basecols = sum(groups.values(),[])
    cols = basecols+sum(extra.values(),[])
    forecasts = []
    for season in ["2023-2024","2024-2025"]:
        past = data[data.season<season]
        fold = data[data.season==season]
        if len(fold)!=1066 or fold[sum(extra.values(),[])].isna().any().any():
            raise ValueError("Incomplete context")
        result = fold[KEYS].copy()
        p = train(past,fold,cols,OUT/"extended_2024_25.npz" if season=="2024-2025" else None)
        result[CLASSES] = p
        forecasts.append(result)
    full = pd.concat(forecasts).merge(pd.read_csv(OUT/"predictions.csv",parse_dates=["date"]),
                                      on=KEYS,validate="1:1")
    full.to_csv(OUT/"extended_predictions.csv",index=False)
    (OUT/"extended_features.json").write_text(json.dumps(extra,indent=2))
    rows = []
    for period,g in [("all",full),*full.groupby("season")]:
        idx = np.arange(len(g)),np.sign(g.home_goals-g.away_goals).to_numpy(dtype=int)+1
        score = -np.log(g[CLASSES].to_numpy()[idx])
        for name,ref in [("core",["none_"+c for c in CLASSES]),("v12",BASE),("market",MARKET)]:
            other = -np.log(g[ref].to_numpy()[idx])
            d = score-other
            lo,hi = interval(d,g.date.dt.to_period("W-SUN").astype(str).to_numpy())
            rows.append(dict(period=period,ref=name,n=len(g),loss=score.mean(),reference=other.mean(),
                             delta=d.mean(),low=lo,high=hi))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/"extended_metrics.csv",index=False)
    print(metrics.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

