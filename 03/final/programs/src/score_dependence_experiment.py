"""Temporal low-score and bivariate Poisson corrections to the dynamic ensemble."""
import json

import numpy as np
import pandas as pd

from advanced_experiment import goal_probabilities, probabilities
from draw_experiment import decisions, evaluate
from dynamic_xg_experiment import COLUMNS, build_ratings, fit_score
from enriched_features_experiment import all_league_features, load_enriched
from experiment import CLASSES, ROOT
from import_lineups import KEYS, digest
from lineup_strong_experiment import split
from market_gap_experiment import MARKET
from market_residual import encode, individual_loss, interval
from transfer_experiment import new_classifier

GRID = [('independent',0.,0.)] + [('dc',a,b) for a in [-.15,-.10,-.05,0.,.05,.10,.15] for b in [0.,-.1,.1]
                                if a or b] + [('bivariate',s,0.) for s in [.05,.10,.20,.30]]


def corrected(rates, spec):
    h,a = rates
    family, intercept, slope = spec
    if family == 'independent':
        return goal_probabilities(h,a)
    if family == 'bivariate':
        shared = intercept*np.minimum(h,a)
        return goal_probabilities(h-shared,a-shared)
    if family != 'dc':
        raise ValueError(f'Unknown family {family}')
    lower = np.maximum(-1/h,-1/a)+1e-10
    upper = np.minimum(1/(h*a),1.)-1e-10
    rho = np.clip(intercept+slope*(h+a-2.6),lower,upper)
    change = np.exp(-h-a)*h*a*rho
    p = goal_probabilities(h,a) + np.column_stack([change,-2*change,change])
    if (p<=0).any() or not np.allclose(p.sum(axis=1),1.):
        raise ValueError('Invalid low-score probabilities')
    return p


def key(row):
    loss,family,a,b = row
    return (loss, family!='independent', b!=0, abs(a)+abs(b), family, a, b)


def estimate(fit,target,c,alpha):
    model = new_classifier(c).fit(fit[COLUMNS],fit.target)
    logit = probabilities(model,target[COLUMNS])
    rates = tuple(m.predict(target) for m in fit_score(fit,alpha))
    return logit,rates


def mix(logit,rates,weight,spec):
    return (1-weight)*logit+weight*corrected(rates,spec)


def run():
    out = ROOT/'results/score_dependence'
    out.mkdir(parents=True,exist_ok=True)
    prev = ROOT/'results/dynamic_xg'
    frozen = pd.read_csv(prev/'selection.csv').query('selected')
    team = all_league_features(load_enriched())
    tuning,settings,predictions = [],[],[]
    ratings = {eta:team.merge(build_ratings(team,eta),on=KEYS,validate='one_to_one') for eta in frozen.eta.unique()}
    for row in frozen.itertuples():
        fit,val,test = split(ratings[row.eta],row.season)
        lp,rates = estimate(fit,val,row.C,row.alpha)
        y = encode(val)
        grid = [(individual_loss(mix(lp,rates,row.score_weight,s),y).mean(),*s) for s in GRID]
        chosen = min(grid,key=key)
        dc = min((r for r in grid if r[1]=='dc'),key=key)
        bivariate = min((r for r in grid if r[1]=='bivariate'),key=key)
        tuning.extend({'season':row.season,'family':f,'intercept_or_share':a,'slope':b,'validation_log_loss':loss,
                       'selected':(loss,f,a,b)==chosen} for loss,f,a,b in grid)
        lp,rates = estimate(pd.concat([fit,val],ignore_index=True),test,row.C,row.alpha)
        frame = test[KEYS+['target']].copy().assign(home_goal_rate=rates[0],away_goal_rate=rates[1])
        for model,params in [('independent',next(r for r in grid if r[1]=='independent')),('selected',chosen),('dc',dc),('bivariate',bivariate)]:
            loss,family,a,b = params
            p = mix(lp,rates,row.score_weight,(family,a,b))
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1.)
            settings.append({'season':row.season,'model':model,'family':family,'intercept_or_share':a,'slope':b,
                             'validation_log_loss':loss,'fit_end':str(fit.date.max().date()),'validation_end':str(val.date.max().date()),
                             'test_start':str(test.date.min().date()),'weight':row.score_weight})
            part = frame.copy().assign(model=model)
            part[CLASSES] = p
            predictions.append(part)
    pred = pd.concat(predictions,ignore_index=True)
    control = pd.read_csv(prev/'predictions.csv',parse_dates=['date'])
    prev_cols = [f'dynamic_{c}' for c in CLASSES]
    pred = pred.merge(control[KEYS+['target']+MARKET+prev_cols],on=KEYS+['target'],how='left',validate='many_to_one')
    independent = pred[pred.model=='independent']
    np.testing.assert_allclose(independent[CLASSES],independent[prev_cols],rtol=1e-9,atol=1e-10)
    assert len(independent)==3198
    metrics = []
    for scope,g in [('all',pred),*list(pred.groupby('league'))]:
        for model,f in g.groupby('model'):
            y,p = encode(f),f[CLASSES].to_numpy()
            loss = individual_loss(p,y)
            delta = loss-individual_loss(f[prev_cols].to_numpy(),y)
            gap = loss-individual_loss(f[MARKET].to_numpy(),y)
            weeks = f.date.dt.to_period('W-SUN').astype(str).to_numpy()
            low,high = interval(delta,weeks)
            ml,mh = interval(gap,weeks)
            metrics.append({'scope':scope,'model':model,'n':len(f),**evaluate(f.target,p,decisions(p)),
                            'delta_dynamic':delta.mean(),'ci95_low':low,'ci95_high':high,'delta_market':gap.mean(),
                            'market_low':ml,'market_high':mh})
    result = pd.DataFrame(metrics)
    for name,f in [('metrics',result),('tuning',pd.DataFrame(tuning)),('selection',pd.DataFrame(settings)),('predictions',pred)]:
        f.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    paths = ['data/enriched_matches.csv','docs/score_dependence_protocol.md','src/score_dependence_experiment.py',
             'src/dynamic_xg_experiment.py','src/advanced_experiment.py','src/enriched_features_experiment.py',
             'results/dynamic_xg/predictions.csv','results/dynamic_xg/selection.csv','requirements.txt']
    meta = {'protocol':'2.3','protocol_commit':'2bb101e','run_date':'2026-11-08','n_evaluation':3198,
            'market_used_in_fit':False,'sha256':{name:digest(ROOT/name) for name in paths}}
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(pd.DataFrame(settings).query("model == 'selected'").to_string(index=False))
    print(result[['scope','model','log_loss','draw_brier','delta_dynamic','ci95_low','ci95_high','delta_market']].to_string(index=False))


if __name__ == '__main__':
    run()
