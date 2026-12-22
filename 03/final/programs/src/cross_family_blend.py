"""Fit convex probability weights on matched prior-season predictions."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from experiment import ROOT
from market_residual import interval

SOURCES = [('transfer_shock','transfer'), ('expanded_market_teacher','soft'),
           ('market_opinion_pool','ensemble')]
CLASSES = ['A','D','H']
KEYS = ['league','season','date','home','away','target']
COLS = [[f'{prefix}_{c}' for c in CLASSES] for _,prefix in SOURCES]
MARKET = [f'early_market_p_{c}' for c in CLASSES]


def load(validation):
    tables = []
    keys = KEYS + (['test_season'] if validation else [])
    name = 'validation_predictions.csv' if validation else 'predictions.csv'
    for i, ((folder,_), cols) in enumerate(zip(SOURCES,COLS)):
        extra = MARKET if not validation and i == 0 else []
        table = pd.read_csv(ROOT/'results'/folder/name,parse_dates=['date'])[keys+cols+extra]
        p = table[cols].to_numpy()
        if not (np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1)):
            raise ValueError(f'Invalid probabilities from {folder}')
        tables.append(table)
    combined = tables[0]
    for table in tables[1:]:
        combined = combined.merge(table,on=keys,how='outer',indicator=True,validate='one_to_one')
        if not combined._merge.eq('both').all():
            raise ValueError('Forecast populations disagree')
        combined = combined.drop(columns='_merge')
    return combined


def tensor(frame):
    return np.stack([frame[cols].to_numpy() for cols in COLS],axis=-1)


def outcome(frame):
    return frame.target.map(dict(zip(CLASSES,range(3)))).to_numpy(dtype=int)


def weights(frame, prior):
    observed = tensor(frame)[np.arange(len(frame)),outcome(frame)]
    def objective(w):
        p = observed @ w
        diff = w-prior
        return -np.log(p).mean()+.005*(diff @ diff), -(observed/p[:,None]).mean(axis=0)+.01*diff
    result = minimize(objective,prior,jac=True,method='SLSQP',bounds=[(0.,1.)]*3,
                      constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(3)},
                      options={'ftol':1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def main():
    test,val = load(False),load(True)
    outputs,settings = [],[]
    for season,fold in test.groupby('season'):
        past = val[val.test_season==season]
        if len(past)!=1066 or len(fold)!=1066 or past.date.max()>=fold.date.min():
            raise ValueError('Unexpected or overlapping season split')
        w = weights(past,np.array([1.,0.,0.]))
        out = fold.copy()
        local = np.zeros((len(fold),3))
        for league in fold.league.unique():
            mask = fold.league==league
            lw = weights(past[past.league==league],w)
            local[mask] = tensor(fold[mask]) @ lw
            settings.append([season,league,*lw])
        settings.append([season,'all',*w])
        for name,p in [('blend',tensor(fold) @ w),('equal',tensor(fold).mean(axis=-1)),('local',local)]:
            np.testing.assert_allclose(p.sum(axis=1),1)
            out[[f'{name}_{c}' for c in CLASSES]] = p
        outputs.append(out)
    pred = pd.concat(outputs,ignore_index=True)
    stats=[]
    for scope,frame in [('all',pred),*list(pred.groupby('league'))]:
        y=outcome(frame)
        weeks=frame.date.dt.to_period('W-SUN').astype(str).to_numpy()
        losses={name:-np.log(frame[[f'{name}_{c}' for c in CLASSES]].to_numpy()[np.arange(len(frame)),y])
                for name in ['blend','equal','local','transfer','early_market_p']}
        for name in ['blend','equal','local']:
            for ref in ['transfer','early_market_p']:
                delta=losses[name]-losses[ref]
                low,high=interval(delta,weeks)
                stats.append(dict(scope=scope,n=len(frame),model=name,reference=ref,log_loss=losses[name].mean(),delta=delta.mean(),low=low,high=high))
    out=ROOT/'results/cross_family_blend'
    out.mkdir(parents=True,exist_ok=True)
    metrics=pd.DataFrame(stats)
    for name,frame in [('predictions',pred),('metrics',metrics),('weights',pd.DataFrame(settings,columns=['season','scope','transfer','soft','ensemble']))]:
        frame.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':
    main()
