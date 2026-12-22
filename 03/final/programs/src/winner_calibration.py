"""Evaluate a past-season correction of home vs away odds, holding draws fixed."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from market_residual import interval
from experiment import ROOT

CLASSES = ['A', 'D', 'H']
LEAGUES = ['epl', 'bundesliga', 'laliga']


def design(frame):
    raw = np.log(frame.transfer_H.to_numpy()/frame.transfer_A.to_numpy())
    league = np.column_stack([frame.league == name for name in LEAGUES])
    return raw, np.column_stack([raw, np.ones(len(frame)), league])


def calibrate(validation, test):
    decisive = validation[validation.target != 'D']
    if decisive.empty or validation.date.max() >= test.date.min():
        raise ValueError('Calibration needs a nonempty strictly earlier season')
    raw, x = design(decisive)
    y = (decisive.target == 'H').to_numpy(dtype=float)

    def loss(w):
        logits = raw + x @ w
        return (np.mean(np.logaddexp(0, logits)-y*logits) + .05*(w @ w),
                x.T @ (expit(logits)-y)/len(y) + .1*w)

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                   bounds=[(-.75, 2)] + [(None, None)]*4)
    if not fit.success:
        raise RuntimeError(fit.message)
    raw, x = design(test)
    conditional = expit(raw + x @ fit.x)
    draw = test.transfer_D.to_numpy()
    return np.column_stack([(1-draw)*(1-conditional), draw, (1-draw)*conditional]), fit.x


def main():
    source = ROOT/'results/transfer_shock'
    test = pd.read_csv(source/'predictions.csv', parse_dates=['date'])
    validation = pd.read_csv(source/'validation_predictions.csv', parse_dates=['date'])
    keys = ['league','season','date','home','away']
    if len(test)!=3198 or test.duplicated(keys).any():
        raise ValueError('Unexpected fixture population')
    outputs, parameters = [], []
    for season, fold in test.groupby('season', sort=True):
        past = validation[validation.test_season == season]
        p, w = calibrate(past, fold)
        np.testing.assert_array_equal(p[:,1], fold.transfer_D)
        if not ((p>0).all() and np.allclose(p.sum(axis=1),1)):
            raise ValueError('Invalid probabilities')
        outputs.append(fold.assign(**{f'candidate_{c}':p[:,i] for i,c in enumerate(CLASSES)}))
        parameters.append(dict(season=season, validation_end=past.date.max().date(),
                               **dict(zip(['slope_shift','intercept',*LEAGUES], w))))
    pred = pd.concat(outputs, ignore_index=True)
    stats = []
    for scope, rows in [('all',pred), *list(pred.groupby('league'))]:
        y = rows.target.map(dict(zip(CLASSES,range(3)))).to_numpy(dtype=int)
        weeks = rows.date.dt.to_period('W-SUN').astype(str).to_numpy()
        losses = {}
        for prefix in ['transfer','candidate','early_market_p']:
            p = rows[[f'{prefix}_{c}' for c in CLASSES]].to_numpy()
            losses[prefix] = -np.log(p[np.arange(len(y)),y])
        for reference in ['transfer','early_market_p']:
            delta = losses['candidate']-losses[reference]
            low,high = interval(delta,weeks)
            stats.append(dict(scope=scope,n=len(rows),reference=reference,
                              candidate_log_loss=losses['candidate'].mean(),reference_log_loss=losses[reference].mean(),
                              delta=delta.mean(),low=low,high=high))
    out = ROOT/'results/winner_calibration'
    out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('predictions',pred),('parameters',pd.DataFrame(parameters)),('metrics',pd.DataFrame(stats))]:
        frame.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == '__main__':
    main()
