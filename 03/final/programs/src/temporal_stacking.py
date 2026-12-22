"""Nested past-only regularized convex stacking on monthly OOF forecasts."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from advanced_experiment import probabilities
from adjusted_players import load
from dynamic_xg_experiment import build_ratings,COLUMNS
from experiment import ROOT,CLASSES
from historical_valuations import FEATURES as VALUE
from import_lineups import CACHE,KEYS,digest
from lineup_change_experiment import fit_score
from market_gap_experiment import MARKET,score_probs
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before
from transfer_experiment import new_classifier
from wide_calendar import build,WIDE

COMPONENTS=[('logistic',v) for v in [.001,.01,.1,1.]]+[('score',v) for v in [.01,.1,1.]]
FEATURES=COLUMNS+VALUE+WIDE
PENALTIES=[1.,.1,.01,.001,0.]


def weight_objective(w,true_probabilities,penalty):
    mix=true_probabilities@w
    delta=w-1/len(w)
    return -np.log(mix).mean()+.5*penalty*np.dot(delta,delta),-(true_probabilities/mix[:,None]).mean(0)+penalty*delta


def fit_weights(p,y,penalty):
    true_probabilities=p[np.arange(len(y))[:,None],np.arange(p.shape[1])[None,:],y[:,None]]
    n=p.shape[1]
    r=minimize(weight_objective,np.ones(n)/n,args=(true_probabilities,penalty),jac=True,
        method='SLSQP',bounds=[(0,1)]*n,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],
        options={'ftol':1e-12,'maxiter':1000})
    if not r.success:raise RuntimeError(r.message)
    weights=np.maximum(r.x,0);return weights/weights.sum()


def component_forecasts(train,test):
    values=[]
    for family,value in COMPONENTS:
        if family=='logistic':p=probabilities(new_classifier(value).fit(train[FEATURES],train.target),test[FEATURES])
        else:p=score_probs(fit_score(train,FEATURES,value),test)
        values.append(p)
    return np.stack(values,axis=1)


def rolling(data,season,fitlog,phase):
    records=[];probabilities_all=[]
    test=data[data.season==season]
    for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
        cutoff=month.start_time;train=training_before(data,cutoff)
        assert train.date.max()<cutoff<=batch.date.min()
        p=component_forecasts(train,batch)
        records.append(batch[KEYS+['target']].copy());probabilities_all.append(p)
        fitlog.append(dict(season=season,phase=phase,month=str(month),cutoff=str(cutoff.date()),
            train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch),n_components=len(COMPONENTS)))
    return pd.concat(records,ignore_index=True),np.concatenate(probabilities_all)


def main():
    out=ROOT/'results/temporal_stacking';out.mkdir(parents=True,exist_ok=True)
    data,_=load();raw=pd.read_csv(CACHE/'games.csv.gz',parse_dates=['date'])
    games=raw[(raw.competition_type=='domestic_league')|((raw.competition_id=='CL')&raw['round'].str.startswith('Group',na=False))].copy()
    games=games[games.date<=data.date.max()]
    correction=data.set_index('game_id').date;mask=games.game_id.isin(correction.index)
    games.loc[mask,'date']=games.loc[mask,'game_id'].map(correction)
    values=pd.read_csv(ROOT/'results/historical_valuations/features_lag30.csv',parse_dates=['date'])
    data=data.merge(build_ratings(data,.05),on=KEYS,validate='one_to_one').merge(values,on=KEYS,validate='one_to_one').merge(build(data,games,40,80),on=KEYS,validate='one_to_one')
    fitlog=[];tuning=[];weights_log=[];outputs=[];oofs=[]
    for season in ['2022-2023','2023-2024','2024-2025']:
        previous=sorted(data.season.unique())[sorted(data.season.unique()).index(season)-1]
        val,p=rolling(data,previous,fitlog,'validation');y=encode(val)
        split_date=pd.Timestamp(str(int(previous[:4])+1)+'-01-01')
        early=(val.date<split_date).to_numpy();late=~early
        assert early.any() and late.any() and val.date[early].max()<val.date[late].min()
        choices=[]
        for penalty in PENALTIES:
            w=fit_weights(p[early],y[early],penalty)
            loss=individual_loss(np.einsum('nmc,m->nc',p[late],w),y[late]).mean()
            choices.append((loss,len(choices),penalty))
        _,_,selected=min(choices)
        tuning.extend(dict(season=season,penalty=penalty,late_validation_log_loss=loss,selected=penalty==selected,
            early_end=str(val.date[early].max().date()),late_start=str(val.date[late].min().date())) for loss,_,penalty in choices)
        weights=fit_weights(p,y,selected)
        weights_log.extend(dict(season=season,component=i,family=family,value=value,weight=float(weights[i]),penalty=selected) for i,(family,value) in enumerate(COMPONENTS))
        validation=val.copy().assign(test_season=season)
        for i in range(len(COMPONENTS)):
            validation[[f'component{i}_{c}' for c in CLASSES]]=p[:,i,:]
        oofs.append(validation)
        test,q=rolling(data,season,fitlog,'test')
        test[[f'stacked_{c}' for c in CLASSES]]=np.einsum('nmc,m->nc',q,weights)
        test[[f'uniform_{c}' for c in CLASSES]]=q.mean(1)
        for i in range(len(COMPONENTS)):test[[f'component{i}_{c}' for c in CLASSES]]=q[:,i,:]
        outputs.append(test)
        print('completed',season,'penalty',selected,'weights',weights.tolist(),flush=True)
    pred=pd.concat(outputs,ignore_index=True)
    control=pd.read_csv(ROOT/'results/wide_calendar/predictions.csv',parse_dates=['date'])
    pred=pred.merge(control[KEYS+['target']+MARKET+[f'{name}_{c}' for name in ['wide','monthly'] for c in CLASSES]],on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],*[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        market=g[MARKET].to_numpy();previous=g[[f'wide_{c}' for c in CLASSES]].to_numpy()
        for name in ['stacked','uniform','wide','monthly','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);dm=loss-individual_loss(market,y);lo,hi=interval(dm,weeks)
            dp=loss-individual_loss(previous,y);pl,ph=interval(dp,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                delta_market=dm.mean(),market_low=lo,market_high=hi,delta_previous=dp.mean(),previous_low=pl,previous_high=ph))
    metrics=pd.DataFrame(rows)
    for name,frame in [('predictions',pred),('metrics',metrics),('oof_predictions',pd.concat(oofs)),('weights',pd.DataFrame(weights_log)),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fitlog))]:frame.to_csv(out/f'{name}.csv',index=False)
    paths=['src/temporal_stacking.py','docs/temporal_stacking_protocol.md','results/historical_valuations/features_lag30.csv','data/enriched_matches.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.6',protocol_commit='171f8fa',run_date='2026-11-29',
        n_matches=len(pred),market_used_for_fit_or_selection=False,components=COMPONENTS,features=FEATURES,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':main()
