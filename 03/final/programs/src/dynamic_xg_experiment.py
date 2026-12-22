"""Opponent-adjusted ratings from historical xG, evaluated without market inputs."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from advanced_experiment import probabilities
from draw_experiment import decisions, evaluate
from enriched_features_experiment import all_league_features, load_enriched
from experiment import CLASSES, ROOT
from import_lineups import KEYS, digest
from lineup_strong_experiment import SEASONS, split
from market_gap_experiment import FEATURES, MARKET, MARKET_PATH, TEAMS, benchmark_join, score_probs
from market_residual import encode, individual_loss, interval
from transfer_experiment import new_classifier

ETA = [.02,.05,.10]
RATINGS = ['home_attack','home_vulnerability','away_attack','away_vulnerability','home_expected_xg','away_expected_xg']
COLUMNS = FEATURES + RATINGS


def build_ratings(data, eta):
    rows = []
    for _, league in data.groupby('league', sort=True):
        state = {}
        level = np.log([1.5,1.2])
        for date,batch in league.groupby('date',sort=True):
            snapshot = {}
            updates = defaultdict(lambda: np.zeros(2))
            offsets = np.zeros(2)
            for team in set(batch.home)|set(batch.away):
                values,last = state.get(team,(np.zeros(2),date))
                snapshot[team] = values * 2**(-(date-last).days/730)
            for r in batch.itertuples():
                h,a = snapshot[r.home],snapshot[r.away]
                mu = np.exp(level+[h[0]+a[1],a[0]+h[1]])
                rows.append({**{k:getattr(r,k) for k in KEYS},**dict(zip(RATINGS,[*h,*a,*mu]))})
                xg = np.array([r.home_xg,r.away_xg])
                if not np.isfinite(xg).all():
                    continue
                d = np.clip((xg-mu)/np.maximum(1.,mu),-2.,2.)
                updates[r.home] += eta*d
                updates[r.away] += eta*d[::-1]
                offsets += .005*d
            for team,delta in updates.items():
                state[team] = (np.clip(snapshot[team]+delta,-1.,1.),date)
            level = np.clip(level+offsets,np.log(.5),np.log(3.))
    return pd.DataFrame(rows)


def fit_score(train, alpha):
    def build():
        encoder = ColumnTransformer([('history',StandardScaler(),COLUMNS),
                                     ('teams',OneHotEncoder(handle_unknown='ignore'),TEAMS)])
        return make_pipeline(encoder,PoissonRegressor(alpha=alpha,max_iter=1000,tol=1e-8))
    return tuple(build().fit(train,train[target]) for target in ['home_goals','away_goals'])


def tune(fit,val):
    y = encode(val)
    choices = []
    outputs = []
    for name,grid,forecast in [
        ('C',[.1,1.,10.],lambda c:probabilities(new_classifier(c).fit(fit[COLUMNS],fit.target),val[COLUMNS])),
        ('alpha',[.001,.01,.1,1.],lambda a:score_probs(fit_score(fit,a),val)),
    ]:
        candidates = [(individual_loss(p,y).mean(),value,p) for value in grid for p in [forecast(value)]]
        _, selected,p = min(candidates,key=lambda x:x[:2])
        outputs.append((selected,p))
        choices.extend({'parameter':name,'value':value,'validation_log_loss':loss,'selected':value==selected} for loss,value,_ in candidates)
    (c,p),(alpha,q) = outputs
    weights = [(individual_loss((1-w)*p+w*q,y).mean(),w) for w in np.linspace(0.,1.,11)]
    loss,w = min(weights)
    choices.extend({'parameter':'score_weight','value':value,'validation_log_loss':l,'selected':value==w} for l,value in weights)
    return loss,c,alpha,w,choices


def train_forecasts(team):
    variants = {eta:team.merge(build_ratings(team,eta),on=KEYS,validate='one_to_one') for eta in ETA}
    forecasts,tuning,selection,splits = [],[],[],[]
    for season in SEASONS:
        choices = []
        for eta,data in variants.items():
            fit,val,test = split(data,season)
            loss,c,alpha,w,rows = tune(fit,val)
            choices.append((loss,eta,c,alpha,w))
            tuning.extend({'season':season,'eta':eta,**r} for r in rows)
        loss,eta,c,alpha,w = min(choices)
        selection.extend({'season':season,'eta':e,'C':cc,'alpha':a,'score_weight':ww,'validation_log_loss':l,'selected':e==eta}
                         for l,e,cc,a,ww in choices)
        fit,val,test = split(variants[eta],season)
        for name,part in [('fit',fit),('validation',val),('test',test)]:
            splits.append({'season':season,'part':name,'n':len(part),'start':str(part.date.min().date()),'end':str(part.date.max().date())})
        train = pd.concat([fit,val],ignore_index=True)
        p = probabilities(new_classifier(c).fit(train[COLUMNS],train.target),test[COLUMNS])
        q = score_probs(fit_score(train,alpha),test)
        part = test[KEYS+['target']+RATINGS].copy().assign(eta=eta)
        for name,values in [('logistic',p),('score',q),('dynamic',(1-w)*p+w*q)]:
            assert np.isfinite(values).all() and (values>0).all() and np.allclose(values.sum(axis=1),1.)
            part[[f'{name}_{c}' for c in CLASSES]] = values
        forecasts.append(part)
    return tuple(pd.DataFrame(v) if i else pd.concat(v,ignore_index=True) for i,v in enumerate([forecasts,tuning,selection,splits]))


def compare(pred):
    rows = []
    for scope,f in [('all',pred),*list(pred.groupby('league')),*list(pred.groupby('market_confidence',observed=True))]:
        y = encode(f)
        p = {name:f[[f'{name}_{c}' for c in CLASSES]].to_numpy() for name in ['old','dynamic','logistic','score']}
        p['market'] = f[MARKET].to_numpy()
        loss = {name:individual_loss(values,y) for name,values in p.items()}
        log_base = individual_loss(f[[f'base_{c}' for c in CLASSES]].to_numpy(),y)
        gap = (log_base-loss['market']).mean()
        weeks = f.date.dt.to_period('W-SUN').astype(str).to_numpy()
        for name,values in p.items():
            dm,do = loss[name]-loss['market'],loss[name]-loss['old']
            ml,mh = interval(dm,weeks)
            ol,oh = interval(do,weeks)
            rows.append({'scope':scope,'model':name,'n':len(f),**evaluate(f.target,values,decisions(values)),
                         'delta_market':dm.mean(),'market_low':ml,'market_high':mh,
                         'delta_old':do.mean(),'old_low':ol,'old_high':oh,
                         'gap_closed_from_logistic':1-dm.mean()/gap if gap>0 else None})
    return pd.DataFrame(rows)


def main():
    out = ROOT/'results/dynamic_xg'
    out.mkdir(parents=True,exist_ok=True)
    pred,tuning,selection,splits = train_forecasts(all_league_features(load_enriched()))
    assert len(pred)==3198
    control_path = ROOT/'results/market_gap/predictions.csv'
    control = pd.read_csv(control_path,parse_dates=['date'])
    for model,prefix in [('ensemble','old'),('logistic','base')]:
        cols = {c:f'{prefix}_{c}' for c in CLASSES}
        old = control[control.model==model][KEYS+['target']+CLASSES].rename(columns=cols)
        pred = pred.merge(old,on=KEYS+['target'],how='left',validate='one_to_one')
        if pred[list(cols.values())].isna().any().any():
            raise ValueError('Missing control prediction')
    pred = benchmark_join(pred,pd.read_csv(MARKET_PATH,parse_dates=['date']))
    pred['market_confidence'] = pd.cut(pred[MARKET].max(axis=1),[0.,.5,.7,1.],right=False,labels=['<0.50','0.50–<0.70','>=0.70'])
    metrics = compare(pred)
    for name,frame in [('predictions',pred),('tuning',tuning),('selection',selection),('splits',splits),('metrics',metrics)]:
        frame.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    paths = ['data/enriched_matches.csv','results/market_gap/predictions.csv','results/market_backtest/market_matches.csv',
             'docs/dynamic_xg_protocol.md','src/dynamic_xg_experiment.py','src/enriched_features_experiment.py',
             'src/market_gap_experiment.py','src/market_residual.py','src/lineup_strong_experiment.py','requirements.txt']
    run = {'protocol':'2.2','protocol_commit':'35396a9','run_date':'2026-11-08','n_evaluation':len(pred),
           'market_used_in_fit':False,'eta_grid':ETA,'features':COLUMNS,'sha256':{p:digest(ROOT/p) for p in paths}}
    (out/'run.json').write_text(json.dumps(run,indent=2)+'\n',encoding='utf-8',newline='\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot = metrics[(metrics.scope=='all') & metrics.model.isin(['old','dynamic'])].set_index('model').loc[['old','dynamic']]
    fig,ax = plt.subplots(figsize=(8,3.1))
    ax.errorbar(plot.delta_market,[0,1],xerr=[plot.delta_market-plot.market_low,plot.market_high-plot.delta_market],
                fmt='o',capsize=5,color='#276558')
    ax.axvline(0,color='#505050',linewidth=1)
    ax.axvline(.005,color='#9a642b',linestyle='--',label='Цель для новой выборки: 0,005')
    ax.set_yticks([0,1],['Прежний ансамбль','Динамические рейтинги xG'])
    ax.set_ylim(1.55,-.55)
    ax.set_xlabel('Отставание от раннего рынка по log loss')
    ax.set_title('3 198 исторических матчей · 95% недельные интервалы')
    ax.legend(loc='lower right',frameon=False)
    fig.tight_layout()
    fig.savefig(out/'market_gap.png',dpi=170)
    plt.close(fig)
    print(selection.to_string(index=False))
    print(metrics[metrics.model.isin(['market','old','dynamic'])][['scope','model','n','log_loss','delta_market','delta_old','old_low','old_high','gap_closed_from_logistic']].to_string(index=False))


if __name__ == '__main__':
    main()
