"""Joint team attack/defense model with exhaustive rolling-month validation."""
from __future__ import annotations
import json
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from advanced_experiment import goal_probabilities,temperature_scale
from enriched_features_experiment import load_enriched
from experiment import ROOT,CLASSES
from hierarchical_outcomes import components
from import_lineups import KEYS,digest
from market_gap_experiment import MARKET
from market_residual import encode,individual_loss,interval

CONFIGS=[dict(id=i,xg_weight=u,half_life=h,alpha=a) for i,(u,h,a) in enumerate(
    product([0.,.5,1.],[960,480,240,120,60],[.1,.01,.001]))]
SEASONS=['2022-2023','2023-2024','2024-2025']


def vocabulary(train):
    leagues=sorted(train.league.unique())
    teams=sorted(set(zip(train.league,train.home))|set(zip(train.league,train.away)))
    return {l:i for i,l in enumerate(leagues)},{t:i for i,t in enumerate(teams)}


def design(frame,leagues,teams):
    n=len(frame);offset=2*len(leagues);nt=len(teams)
    rows=[];cols=[]
    for j,r in enumerate(frame.itertuples()):
        if r.league not in leagues:raise ValueError('Unknown league')
        for side,(own,opp) in enumerate([(r.home,r.away),(r.away,r.home)]):
            row=2*j+side
            rows.append(row);cols.append(2*leagues[r.league]+side)
            if (r.league,own) in teams:
                rows.append(row);cols.append(offset+teams[r.league,own])
            if (r.league,opp) in teams:
                rows.append(row);cols.append(offset+nt+teams[r.league,opp])
    return csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(2*n,offset+2*nt))


def objective(coef,x,target,weights,penalty):
    z=x@coef;rate=np.exp(z)
    value=np.dot(weights,rate-target*z)+.5*np.dot(penalty,coef**2)
    gradient=np.asarray(x.T@(weights*(rate-target))).ravel()+penalty*coef
    return value,gradient


def fit(train,cutoff,config):
    if not (train.date<cutoff).all():raise ValueError('Training reaches cutoff')
    if config['xg_weight']>0:train=train.dropna(subset=['home_xg','away_xg'])
    leagues,teams=vocabulary(train);x=design(train,leagues,teams)
    goals=train[['home_goals','away_goals']].to_numpy()
    if config['xg_weight']:
        targets=(1-config['xg_weight'])*goals+config['xg_weight']*train[['home_xg','away_xg']].to_numpy()
    else:targets=goals
    age=(cutoff-train.date).dt.days.to_numpy()
    weights=np.repeat(2.**(-age/config['half_life']),2);weights/=weights.sum()
    penalty=np.full(x.shape[1],config['alpha']);penalty[:2*len(leagues)]=0
    start=np.zeros(x.shape[1])
    for league,index in leagues.items():
        mask=(train.league==league).to_numpy()
        for side in range(2):
            start[2*index+side]=np.log(max(np.average(targets[mask,side],weights=weights[::2][mask]),.1))
    result=minimize(objective,start,args=(x,targets.ravel(),weights,penalty),jac=True,
        method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
    if not result.success:raise RuntimeError(f"Fit failed {config} {cutoff}: {result.message}")
    return dict(leagues=leagues,teams=teams,coef=result.x),dict(n_train=len(train),train_end=str(train.date.max().date()),
        iterations=int(result.nit),gradient_norm=float(np.linalg.norm(result.jac,np.inf)),objective=float(result.fun))


def predict(model,test):
    rates=np.exp(design(test,model['leagues'],model['teams'])@model['coef']).reshape(-1,2)
    p=goal_probabilities(rates[:,0],rates[:,1])
    if not(np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)):raise ValueError('Invalid prediction')
    return p


def rolling(data,season,config,cache,fitlog,phase):
    test=data[data.season==season].copy();outputs=[]
    for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
        cutoff=month.start_time;key=(config['id'],str(month))
        if key not in cache:
            model,info=fit(data[data.date<cutoff],cutoff,config)
            p=predict(model,batch)
            cache[key]=p
            fitlog.append(dict(config_id=config['id'],season=season,month=str(month),phase=phase,
                cutoff=str(cutoff.date()),n_test=len(batch),**info))
        part=batch[KEYS+['target']].copy();part[CLASSES]=cache[key];outputs.append(part)
    return pd.concat(outputs,ignore_index=True)


def choose(validation):
    rows=[]
    for cid,part in validation.groupby('config_id',sort=True):
        p=part[CLASSES].to_numpy();y=encode(part)
        for temperature in [1.,.9,1.1]:
            loss=individual_loss(temperature_scale(p,temperature),y).mean()
            rows.append(dict(config_id=int(cid),temperature=temperature,validation_log_loss=float(loss)))
    table=pd.DataFrame(rows)
    # Stable order gives the protocol tie break.
    best=table.sort_values('validation_log_loss',kind='stable').iloc[0]
    per_config=table.sort_values('validation_log_loss',kind='stable').drop_duplicates('config_id')
    robust=per_config.head(5)
    pure={}
    for label,u in [('diagnostic_goals',0.),('diagnostic_xg',1.)]:
        allowed=[c['id'] for c in CONFIGS if c['xg_weight']==u]
        pure[label]=per_config[per_config.config_id.isin(allowed)].iloc[0]
    return table,best,robust,pure


def metrics(pred):
    rows=[]
    groups=[('all',pred)]
    for axis in ['league','season']:
        groups.extend((f'{axis}:{v}',g) for v,g in pred.groupby(axis))
    for scope,g in groups:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        market=g[MARKET].to_numpy();base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy()
        md,mw=components(market,y)
        for name in ['selected','robust','diagnostic_goals','diagnostic_xg','monthly','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);delta=loss-individual_loss(market,y);lo,hi=interval(delta,weeks)
            db=loss-individual_loss(base,y);bl,bh=interval(db,weeks);d,w=components(p,y)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi,
                delta_base=db.mean(),base_low=bl,base_high=bh,draw_gap=(d-md).mean(),winner_gap=(w-mw).mean(),
                point_market_level=bool(delta.mean()<=0),historical_market_criterion=bool(hi<=0)))
    return pd.DataFrame(rows)


def main():
    out=ROOT/'results/joint_strength';out.mkdir(parents=True,exist_ok=True)
    data=load_enriched().sort_values(['date','league','home','away']).reset_index(drop=True)
    cache={};fitlog=[];validation_all=[];tuning_all=[];selections=[];outputs=[]
    for season in SEASONS:
        previous=sorted(data.season.unique())[sorted(data.season.unique()).index(season)-1]
        parts=[]
        for config in CONFIGS:
            part=rolling(data,previous,config,cache,fitlog,'validation').assign(config_id=config['id'])
            parts.append(part)
            print('validation',season,config['id']+1,'/',len(CONFIGS),flush=True)
        validation=pd.concat(parts,ignore_index=True)
        table,best,robust,pure=choose(validation)
        validation_all.append(validation.assign(evaluation_season=season))
        tuning_all.append(table.assign(evaluation_season=season))
        selection=dict(season=season,validation_season=previous,selected=best.to_dict(),
            robust=robust.to_dict('records'),**{name:row.to_dict() for name,row in pure.items()})
        selections.append(selection)
        chosen={'selected':[best],'robust':[r for _,r in robust.iterrows()],**{name:[row] for name,row in pure.items()}}
        result=None
        for name,members in chosen.items():
            predictions=[]
            for member in members:
                config=CONFIGS[int(member['config_id'])]
                part=rolling(data,season,config,cache,fitlog,'test')
                predictions.append(temperature_scale(part[CLASSES].to_numpy(),float(member['temperature'])))
            if result is None:result=part[KEYS+['target']].copy()
            result[[f'{name}_{c}' for c in CLASSES]]=np.mean(predictions,axis=0)
        outputs.append(result)
        print('completed season',season,selection,flush=True)
    pred=pd.concat(outputs,ignore_index=True)
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    pred=pred.merge(control[KEYS+['target']+MARKET+[f'monthly_{c}' for c in CLASSES]],on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    result=metrics(pred)
    frames={'predictions':pred,'metrics':result,'tuning':pd.concat(tuning_all,ignore_index=True),
        'validation_predictions':pd.concat(validation_all,ignore_index=True),'fits':pd.DataFrame(fitlog),'configurations':pd.DataFrame(CONFIGS)}
    for name,frame in frames.items():frame.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/joint_strength.py','docs/joint_strength_protocol.md','data/enriched_matches.csv','results/monthly_adaptation/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.2',protocol_commit='3d40f29',run_date='2026-11-22',
        n_matches=len(pred),n_model_fits=len(fitlog),n_validation_configurations=len(CONFIGS),market_used_for_fit_or_selection=False,
        primary='selected_minus_market',sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(result.to_string(index=False))


if __name__=='__main__':main()
