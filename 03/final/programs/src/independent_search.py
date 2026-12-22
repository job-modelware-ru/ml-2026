"""Bounded historical search of independent recency-weighted model ensembles."""
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from advanced_experiment import probabilities,temperature_scale
from dynamic_xg_experiment import build_ratings,COLUMNS
from enriched_features_experiment import all_league_features,load_enriched
from experiment import ROOT,CLASSES
from hierarchical_outcomes import components
from import_lineups import KEYS,digest
from lineup_strong_experiment import split
from market_gap_experiment import MARKET,TEAMS,score_probs
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before

HALF_LIVES=[None,730,365]
GRIDS={'logistic':[.01,.1,1.],'score':[.001,.01,.1,1.],'boost':[7,15]}


def sample_weights(train,half_life):
    if half_life is None:return np.ones(len(train))
    age=(train.date.max()-train.date).dt.days.to_numpy()
    weights=2.**(-age/half_life)
    return weights/weights.mean()


def forecast(train,test,family,value,half_life):
    weight=sample_weights(train,half_life)
    if family=='logistic':
        m=make_pipeline(StandardScaler(),LogisticRegression(C=value,max_iter=2000))
        m.fit(train[COLUMNS],train.target,logisticregression__sample_weight=weight)
        return probabilities(m,test[COLUMNS])
    if family=='boost':
        m=HistGradientBoostingClassifier(max_leaf_nodes=value,learning_rate=.05,max_iter=150,
            min_samples_leaf=50,l2_regularization=10,early_stopping=False,random_state=42)
        m.fit(train[COLUMNS],train.target,sample_weight=weight)
        return probabilities(m,test[COLUMNS])
    if family!='score':raise ValueError(family)
    def model(target):
        encoder=ColumnTransformer([('history',StandardScaler(),COLUMNS),
            ('teams',OneHotEncoder(handle_unknown='ignore'),TEAMS)])
        m=make_pipeline(encoder,PoissonRegressor(alpha=value,max_iter=1000,tol=1e-8))
        return m.fit(train,train[target],poissonregressor__sample_weight=weight)
    return score_probs(tuple(model(t) for t in ['home_goals','away_goals']),test)


def choose_models(fit,val):
    target=encode(val);chosen={};predictions={};rows=[]
    for family,grid in GRIDS.items():
        candidates=[]
        for half in HALF_LIVES:
            for value in grid:
                p=forecast(fit,val,family,value,half)
                loss=individual_loss(p,target).mean()
                candidates.append((loss,len(candidates),value,half,p))
        loss,index,value,half,p=min(candidates,key=lambda r:r[:2])
        chosen[family]={'value':value,'half_life':half}
        predictions[family]=p
        rows.extend(dict(family=family,value=v,half_life=h,validation_log_loss=l,selected=i==index)
                    for l,i,v,h,_ in candidates)
    return chosen,predictions,rows


def choose_ensemble(predictions,targets):
    rows=[]
    for i in range(5):
        for j in range(5-i):
            weights=np.array([i,j,4-i-j])/4
            p=sum(w*predictions[name] for w,name in zip(weights,GRIDS))
            for temperature in [1.,.8,1.2]:
                loss=individual_loss(temperature_scale(p,temperature),targets).mean()
                rows.append(dict(logistic_weight=weights[0],score_weight=weights[1],boost_weight=weights[2],
                    temperature=temperature,validation_log_loss=loss))
    index=min(range(len(rows)),key=lambda i:rows[i]['validation_log_loss'])
    for i,r in enumerate(rows):r['selected']=i==index
    return rows[index],rows


def summarize(pred):
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],
                    *[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        market=g[MARKET].to_numpy();base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy()
        for name in ['search','logistic','score','boost','monthly','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);delta=loss-individual_loss(market,y)
            lo,hi=interval(delta,weeks);db=loss-individual_loss(base,y);bl,bh=interval(db,weeks)
            d,w=components(p,y)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi,
                delta_base=db.mean(),base_low=bl,base_high=bh,draw_loss=d.mean(),winner_loss=w.mean(),
                point_market_level=bool(delta.mean()<=0),historical_market_criterion=bool(hi<=0)))
    return pd.DataFrame(rows)


def main():
    out=ROOT/'results/independent_search';out.mkdir(parents=True,exist_ok=True)
    team=all_league_features(load_enriched())
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    tuning=[];mixing=[];fits=[];forecasts=[];selections=[]
    for s in settings.itertuples():
        data=team.merge(build_ratings(team,s.eta),on=KEYS,validate='one_to_one')
        fit,val,test=split(data,s.season)
        chosen,validation,rows=choose_models(fit,val)
        mixture,mix_rows=choose_ensemble(validation,encode(val))
        tuning.extend(dict(season=s.season,**r) for r in rows)
        mixing.extend(dict(season=s.season,**r) for r in mix_rows)
        selections.append(dict(season=s.season,eta=s.eta,components=chosen,ensemble=mixture))
        test=test.copy();test['month']=test.date.dt.to_period('M')
        for month,batch in test.groupby('month',sort=True):
            cutoff=month.start_time;train=training_before(data,cutoff)
            assert train.date.max()<cutoff<=batch.date.min()
            part=batch[KEYS+['target']].copy();combined=np.zeros((len(batch),3))
            for family,params in chosen.items():
                p=forecast(train,batch,family,params['value'],params['half_life'])
                part[[f'{family}_{c}' for c in CLASSES]]=p
                combined+=mixture[f'{family}_weight']*p
            p=temperature_scale(combined,mixture['temperature'])
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            part[[f'search_{c}' for c in CLASSES]]=p;forecasts.append(part)
            fits.append(dict(season=s.season,month=str(month),cutoff=str(cutoff.date()),
                train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch)))
        print('selected',s.season,chosen,mixture,flush=True)
    pred=pd.concat(forecasts,ignore_index=True).merge(control[KEYS+['target']+[f'monthly_{c}' for c in CLASSES]+MARKET],
        on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    metrics=summarize(pred)
    for name,frame in [('predictions',pred),('metrics',metrics),('tuning',pd.DataFrame(tuning)),
                       ('ensemble_tuning',pd.DataFrame(mixing)),('fits',pd.DataFrame(fits))]:
        frame.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=metrics[(metrics.model.isin(['search','monthly'])) & ~metrics.scope.str.startswith('season:')]
    x=m.delta_market.to_numpy();fig,ax=plt.subplots(figsize=(10,5))
    ax.errorbar(x,range(len(m)),xerr=[x-m.market_low.to_numpy(),m.market_high.to_numpy()-x],fmt='o',capsize=4)
    ax.set_yticks(range(len(m)),m.scope+' / '+m.model);ax.axvline(0,color='black',lw=1)
    ax.set_xlabel('Log loss difference vs early market; 95% weekly interval')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    paths=['src/independent_search.py','docs/independent_search_protocol.md','data/enriched_matches.csv',
        'results/dynamic_xg/selection.csv','results/monthly_adaptation/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.0',protocol_commit='996d6cc',run_date='2026-11-22',
        market_used_for_training_or_selection=False,n_matches=len(pred),primary='search_minus_market',
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics[metrics.scope=='all'].to_string(index=False))


if __name__=='__main__':main()
