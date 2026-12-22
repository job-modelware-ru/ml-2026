"""Season-forward decisive-outcome model using opponent-adjusted scoring innovations."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from catboost import CatBoostClassifier

from standalone_score import build,FEATURES
from table_stakes import ROOT,KEYS,BASE,MARKET,CLASSES
from market_residual import interval


def venue_form(frame):
    rows = []
    memory = defaultdict(lambda:np.zeros(2))
    for day,batch in frame.groupby("date",sort=True):
        updates = []
        for r in batch.itertuples():
            home = memory[r.league,r.home,"home"]
            away = memory[r.league,r.away,"away"]
            rows.append(dict(**{k:getattr(r,k) for k in KEYS},venue_home=home[0]+away[1],
                             venue_away=away[0]+home[1],home_matchup=r.home_attack+r.away_defence,
                             away_matchup=r.away_attack+r.home_defence))
            if r.inverse_valid:
                expected = np.exp([r.market_log_home_rate,r.market_log_away_rate])
                goals = np.array([r.home_goals,r.away_goals])
                xg = np.array([r.home_xg,r.away_xg])
                signal = np.where(np.isfinite(xg),.6*xg+.4*goals,goals)
                error = np.clip(signal-expected,-3,3)
                updates.extend([(home,error),(away,error[::-1])])
        for state,error in updates:
            state[:] = .85*state+.15*error
    return frame.merge(pd.DataFrame(rows),on=KEYS,validate="1:1")


def main():
    out = ROOT/"results/matchup_winner"
    out.mkdir(exist_ok=True)
    data,_ = build(pd.read_csv(ROOT/"data/division_market_matches.csv",parse_dates=["date"]))
    data = venue_form(data)
    cols = FEATURES+["venue_home","venue_away","home_matchup","away_matchup"]
    archive = pd.read_csv(ROOT/"results/transfer_shock/predictions.csv",parse_dates=["date"])
    parts,settings = [],[]
    for season,batch in archive.groupby("season"):
        train = data[(data.season<season)&data.home_goals.ne(data.away_goals)]
        batch = batch.merge(data[KEYS+cols],on=KEYS,validate="1:1")
        if train.date.max()>=batch.date.min() or len(batch)!=1066:
            raise ValueError("Invalid split")
        weight = 2.**(-(train.date.max()-train.date).dt.days.to_numpy()/1461)
        model = CatBoostClassifier(iterations=350,depth=4,learning_rate=.035,thread_count=4,
                                  random_seed=42,verbose=False,allow_writing_files=False)
        model.fit(train[cols],train.home_goals.gt(train.away_goals).astype(int),sample_weight=weight)
        logits = model.predict(batch[cols],prediction_type="RawFormulaVal")
        prior = np.log(batch.transfer_H/batch.transfer_A)
        for name,w in [("matchup",.25),("pure",1.)]:
            home = expit((1-w)*prior+w*logits)
            draw = batch.transfer_D
            batch[[name+"_"+c for c in CLASSES]] = np.column_stack([(1-home)*(1-draw),draw,home*(1-draw)])
            np.testing.assert_array_equal(batch[name+"_D"],batch.transfer_D)
        parts.append(batch)
        settings.append(dict(season=season,train_games=len(train),last_training_date=train.date.max()))
    pred = pd.concat(parts)
    pred.to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(settings).to_csv(out/"splits.csv",index=False)
    rows = []
    for period,g in [("all",pred),*pred.groupby("season")]:
        for task,f in [("1X2",g),("winner",g[g.target!="D"])]:
            y = f.target.map(dict(zip(CLASSES,range(3)))).to_numpy()
            def losses(prefix):
                p = f[[prefix+"_"+c for c in CLASSES]].to_numpy()
                np.testing.assert_allclose(p.sum(axis=1),1)
                true = p[np.arange(len(y)),y]
                return -np.log(true/(1-p[:,1]) if task=="winner" else true)
            for name in ["matchup","pure"]:
                for ref in ["transfer","early_market_p"]:
                    loss,base = losses(name),losses(ref)
                    delta = loss-base
                    low,high = interval(delta,f.date.dt.to_period("W-SUN").astype(str).to_numpy())
                    rows.append(dict(period=period,task=task,model=name,ref=ref,n=len(f),
                                     loss=loss.mean(),reference=base.mean(),delta=delta.mean(),low=low,high=high))
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"metrics.csv",index=False)
    print(summary.query("period=='all' or (task=='1X2' and model=='matchup' and ref=='transfer')").to_string(index=False))


if __name__=="__main__":
    main()
