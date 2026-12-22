"""Pooled comparison after reconstructing pre-test training history for all 115 inputs."""
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import european_minutes
import table_stakes
import shot_surprise
import tactical_workload
from joint_feature_model import assemble,train,OUT,ROOT,KEYS,CLASSES,BASE,MARKET


def feature_history():
    data,groups = assemble()
    columns = sum(groups.values(),[])
    for build in [shot_surprise.historical_features,table_stakes.historical_features,
                  tactical_workload.historical_features,lambda:european_minutes.build(*european_minutes.load_data())[0]]:
        frame = build()
        frame.date = pd.to_datetime(frame.date)
        cols = [c for c in frame if c not in KEYS]
        data = data.merge(frame,on=KEYS,validate="1:1")
        columns.extend(cols)
    if len(data)!=6396 or len(set(columns))!=115:
        raise ValueError("Incomplete feature history")
    return data,columns


def main():
    data,columns = feature_history()
    rows = []
    for season in sorted(data.season.unique())[-3:]:
        past,fold = data[data.season<season],data[data.season==season]
        if past.date.max()>=fold.date.min() or len(fold)!=1066:
            raise ValueError("Invalid training split")
        part = fold[KEYS+MARKET+["home_goals","away_goals"]].copy()
        part[CLASSES] = train(past,fold,columns)
        rows.append(part)
    v12 = pd.read_csv(ROOT/"results/transfer_shock/predictions.csv",parse_dates=["date"])
    full = pd.concat(rows).merge(v12[KEYS+BASE],on=KEYS,validate="1:1")
    if len(full)!=3198:
        raise ValueError("Incomplete comparison")
    idx = np.arange(len(full)),1+np.sign(full.home_goals-full.away_goals).to_numpy(dtype=int)
    scores = []
    for name,cols in [("fusion_115",CLASSES),("v12",BASE),("market",MARKET)]:
        p = full[cols].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1),1)
        scores.append(dict(model=name,n=len(full),loss=-np.log(p[idx]).mean()))
    full.to_csv(OUT/"pooled_predictions.csv",index=False)
    summary = pd.DataFrame(scores)
    summary.to_csv(OUT/"pooled_metrics.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
