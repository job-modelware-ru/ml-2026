"""Forecast an individual player's subsequent season-only adjusted rating."""
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from player_market import load_rosters
from replacement_stints import fit_data, OUT


def snapshot(matrix, values, dates, mask, cutoff, columns, ids):
    duration, goals, xg = values[mask].T
    weights = duration * 2**(-((cutoff-dates[mask]).days.to_numpy())/730)
    model = Ridge(alpha=40, solver="lsqr", fit_intercept=False, tol=1e-8)
    model.fit(matrix[mask], np.column_stack([goals,xg]), sample_weight=weights)
    minutes = np.asarray(abs(matrix[mask][:,columns]).T @ duration).ravel()*90
    return pd.DataFrame(dict(player_id=ids, goals=model.coef_[0,columns],
                             xg=model.coef_[1,columns], minutes=minutes))


def main():
    fx,xi = load_rosters()
    vocab,matrix,dates,values,_ = fit_data(fx,xi)
    names = vocab.get_feature_names_out()
    cols = np.flatnonzero([k.startswith("player_") for k in names])
    ids = [int(names[c][7:]) for c in cols]
    examples,checks,forecasts,calibration = [],[],[],[]
    for year in range(2020,2025):
        cut = pd.Timestamp(year,8 if year==2020 else 7,1)
        # 2019/20 finished in August during the pandemic; start after its last match.
        if year==2020:
            cut = pd.Timestamp("2020-08-15")
        end = pd.Timestamp(year+1,7,1)
        past = snapshot(matrix,values,dates,dates<cut,cut,cols,ids)
        new = snapshot(matrix,values,dates,(dates>=cut)&(dates<end),end,cols,ids)
        sample = past[past.minutes>=900].merge(new[new.minutes>=900],on="player_id",suffixes=("","_following"))
        sample["target"] = (sample.goals_following+sample.xg_following)/2
        sample["year"] = year
        if examples:
            train = pd.concat(examples)
            weights = nnls(train[["goals","xg"]].to_numpy(),train.target.to_numpy())[0]
            calibration.append(dict(valid_from=cut, goal_weight=weights[0], xg_weight=weights[1],
                                    last_training_year=int(train.year.max()), players_seasons=len(train)))
            sample["forecast"] = sample[["goals","xg"]] @ weights
            sample["equal"] = (sample.goals+sample.xg)/2
            previous_equal = (train.goals+train.xg)/2
            scale = nnls(previous_equal.to_numpy()[:,None],train.target.to_numpy())[0][0]
            sample["scaled_equal"] = scale*sample.equal
            forecasts.append(sample.copy())
        examples.append(sample)
        checks.append(dict(year=year,players=len(sample),observed_end=dates[(dates>=cut)&(dates<end)].max()))
    pd.DataFrame(calibration).to_csv(OUT/"strength_calibration.csv",index=False)
    history = pd.concat(examples)
    weights = nnls(history[["goals","xg"]].to_numpy(),history.target.to_numpy())[0]
    current = pd.read_csv(OUT/"player_ratings.csv")
    current["strength"] = current[["goal_rapm","xg_rapm"]].to_numpy() @ weights
    eligible = current.minutes.ge(900) & current.role.notna()
    current.loc[eligible,"strength_rank"] = current[eligible].groupby("role").strength.rank(ascending=False)
    current[["player_id","name","last_club","role","minutes","as_of","goal_rapm","xg_rapm","strength","strength_rank"]].to_csv(OUT/"future_strength.csv",index=False)
    test = pd.concat(forecasts)
    test.to_csv(OUT/"strength_validation.csv",index=False)
    print(checks,weights)
    for k in ["forecast","scaled_equal","equal","zero"]:
        pred = 0*test.target if k=="zero" else test[k]
        print(k,len(test),np.sqrt(np.mean((pred-test.target)**2)),spearmanr(pred,test.target).statistic if k!="zero" else None)
    print(current[current.name.isin(["Harry Kane","Rodri","Marc-André ter Stegen","Robert Lewandowski"])][["name","strength","strength_rank"]])


if __name__=="__main__":
    main()
