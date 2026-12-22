"""Update team-specific forecast errors only after the full match day."""
import numpy as np
import pandas as pd
from scipy.special import expit
from experiment import ROOT
from market_residual import interval

CLASSES = ['A','D','H']


def forecast(past, test):
    if past.empty or past.date.max() >= test.date.min():
        raise ValueError('Previous-season history required')
    state = {}
    output = {}
    for date, matches in pd.concat([past,test]).groupby('date',sort=True):
        updates = []
        for row in matches.itertuples():
            teams = [(row.league,row.home),(row.league,row.away)]
            estimates = []
            for team in teams:
                count,total,previous = state.get(team,(0.,0.,date))
                decay = 2**(-(date-previous).days/180)
                estimates.append((count*decay,total*decay))
            home,away = [total/(20+count) for count,total in estimates]
            logits = np.log(row.transfer_H/row.transfer_A)
            q = expit(logits+4*(home-away))
            if row.Index in test.index:
                output[row.Index] = [(1-row.transfer_D)*(1-q),row.transfer_D,(1-row.transfer_D)*q]
            if row.target != 'D':
                residual = float(row.target=='H')-expit(logits)
                updates.extend(zip(teams,[residual,-residual]))
        for team,residual in updates:
            count,total,previous = state.get(team,(0.,0.,date))
            decay = 2**(-(date-previous).days/180)
            state[team] = (count*decay+1,total*decay+residual,date)
    return np.array([output[i] for i in test.index])


def main():
    source = ROOT/'results/transfer_shock'
    test = pd.read_csv(source/'predictions.csv',parse_dates=['date'])
    past = pd.read_csv(source/'validation_predictions.csv',parse_dates=['date'])
    if len(test)!=3198 or test.duplicated(['league','date','home','away']).any():
        raise ValueError('Unexpected fixture population')
    outputs = []
    for season,fold in test.groupby('season'):
        val = past[past.test_season==season].reset_index(drop=True)
        val.index -= len(val)
        p = forecast(val,fold)
        np.testing.assert_array_equal(p[:,1],fold.transfer_D)
        np.testing.assert_allclose(p.sum(axis=1),1)
        outputs.append(fold.assign(**{f'candidate_{c}':p[:,i] for i,c in enumerate(CLASSES)}))
    pred = pd.concat(outputs,ignore_index=True)
    stats=[]
    for scope,f in [('all',pred),*list(pred.groupby('league'))]:
        y=f.target.map(dict(zip(CLASSES,range(3)))).to_numpy(dtype=int)
        weeks=f.date.dt.to_period('W-SUN').astype(str).to_numpy()
        losses={name:-np.log(f[[f'{name}_{c}' for c in CLASSES]].to_numpy()[np.arange(len(f)),y])
                for name in ['candidate','transfer','early_market_p']}
        for ref in ['transfer','early_market_p']:
            delta=losses['candidate']-losses[ref]
            low,high=interval(delta,weeks)
            stats.append(dict(scope=scope,n=len(f),reference=ref,log_loss=losses['candidate'].mean(),delta=delta.mean(),low=low,high=high))
    out=ROOT/'results/team_error'
    out.mkdir(parents=True,exist_ok=True)
    metrics=pd.DataFrame(stats)
    pred.to_csv(out/'predictions.csv',index=False,lineterminator='\n')
    metrics.to_csv(out/'metrics.csv',index=False,lineterminator='\n')
    print(metrics.to_string(index=False))


if __name__ == '__main__':
    main()
