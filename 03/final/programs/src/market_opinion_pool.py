"""Closing-supervised opinion pool, selected strictly before the test season."""
import json
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from market_residual import MARKET,encode,individual_loss,interval
from market_closing_history import CLOSING
from market_distillation import kl

MEMBERS=['backbone','teacher','state_market','joint','context']
GRID=[dict(pool=p,temperature=t,penalty=l) for p,t,l in product(['arithmetic','geometric'],[.9,1.,1.1],[0.,.01,.1,1.])]


def combine(experts,weights,pool,temperature):
    if pool=='arithmetic':logits=np.log(np.einsum('m,nmc->nc',weights,experts))/temperature
    elif pool=='geometric':logits=np.einsum('m,nmc->nc',weights,np.log(experts))/temperature
    else:raise ValueError(pool)
    return softmax(logits,axis=1)


def objective(weights,experts,target,pool,temperature,penalty):
    if pool=='arithmetic':
        raw=np.einsum('m,nmc->nc',weights,experts);logits=np.log(raw)/temperature;derivatives=experts/raw[:,None,:]
    else:
        derivatives=np.log(experts);logits=np.einsum('m,nmc->nc',weights,derivatives)/temperature
    lp=logits-logsumexp(logits,axis=1,keepdims=True);p=np.exp(lp)
    diff=weights-1/experts.shape[1]
    value=-(target*lp).sum()/len(target)+.5*penalty*(diff@diff)
    gradient=np.einsum('nc,nmc->m',p-target,derivatives)/(len(target)*temperature)+penalty*diff
    return value,gradient


def fit(experts,target,config):
    n=experts.shape[1]
    result=minimize(objective,np.ones(n)/n,args=(experts,target,config['pool'],config['temperature'],config['penalty']),
        jac=True,method='SLSQP',bounds=[(0,1)]*n,constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
        options={'maxiter':1000,'ftol':1e-12})
    if not result.success:raise RuntimeError(result.message)
    weights=np.maximum(result.x,0);weights/=weights.sum()
    return weights


def load_forecasts(validation=False):
    filename='validation_predictions.csv' if validation else 'predictions.csv'
    join=KEYS+['target']+(['test_season'] if validation else [])
    source=pd.read_csv(ROOT/f'results/context_goal_state/{filename}',parse_dates=['date'])
    data=source[join+MARKET+[f'context_{c}' for c in CLASSES]].copy()
    for folder,prefix,name in [('expanded_market_teacher','tree','teacher'),('dynamic_market','dynamic','state_market'),('joint_goal_ranges','joint','joint')]:
        old=pd.read_csv(ROOT/f'results/{folder}/{filename}',parse_dates=['date'])
        old=old[join+[f'{prefix}_{c}' for c in CLASSES]].rename(columns={f'{prefix}_{c}':f'{name}_{c}' for c in CLASSES})
        data=data.merge(old,on=join,validate='one_to_one')
    backbone=pd.read_csv(ROOT/'results/dynamic_market/backbone_predictions.csv',parse_dates=['date'])
    data=data.merge(backbone,on=KEYS,validate='one_to_one')
    closing=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date'])
    data=data.merge(closing[KEYS+CLOSING],on=KEYS,validate='one_to_one')
    return data.sort_values(['date','league','home','away']).reset_index(drop=True)


def tensor(frame):
    return np.stack([frame[[f'{m}_{c}' for c in CLASSES]].to_numpy() for m in MEMBERS],axis=1)


def main():
    out=ROOT/'results/market_opinion_pool';out.mkdir(parents=True,exist_ok=True)
    validation=load_forecasts(True);test=load_forecasts(False);outputs=[];tuning=[];selections=[];validations=[]
    for season in ['2022-2023','2023-2024','2024-2025']:
        val=validation[validation.test_season==season];batch=test[test.season==season]
        assert len(val)==len(batch)==1066 and val.date.max()<batch.date.min()
        x=tensor(val);xt=tensor(batch);target=val[CLOSING].to_numpy();choices=[]
        fallback=dict(pool='arithmetic',temperature=1.,penalty=None,weights=[0.,0.,0.,1.,0.],baseline_only=True)
        p=combine(x,np.array(fallback['weights']),'arithmetic',1.)
        choices.append(dict(**fallback,validation_log_loss=float(individual_loss(p,encode(val)).mean()),validation_kl=float(kl(target,p).mean())))
        for config in GRID:
            weights=fit(x,target,config);p=combine(x,weights,config['pool'],config['temperature'])
            choices.append(dict(**config,weights=weights.tolist(),baseline_only=False,validation_log_loss=float(individual_loss(p,encode(val)).mean()),validation_kl=float(kl(target,p).mean())))
        index=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);selected=choices[index]
        for i,row in enumerate(choices):
            tuning.append(dict(season=season,candidate=i,selected=i==index,**{k:v for k,v in row.items() if k!='weights'},**{f'weight_{m}':w for m,w in zip(MEMBERS,row['weights'])}))
        selections.append(dict(season=season,validation_end=str(val.date.max().date()),selection=selected))
        p=combine(xt,np.array(selected['weights']),selected['pool'],selected['temperature'])
        part=batch[KEYS+['target']+MARKET+[f'{m}_{c}' for m in MEMBERS for c in CLASSES]].copy()
        part[[f'ensemble_{c}' for c in CLASSES]]=p;part[[f'uniform_{c}' for c in CLASSES]]=xt.mean(axis=1);outputs.append(part)
        vp=val[KEYS+['target']+['test_season']].copy();vp[[f'ensemble_{c}' for c in CLASSES]]=combine(x,np.array(selected['weights']),selected['pool'],selected['temperature']);validations.append(vp)
        print('pool selection',season,selected,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198
    metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',g) for s,g in pred.groupby('season')],*[(f'league:{s}',g) for s,g in pred.groupby('league')]]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        controls={m:individual_loss(g[[f'{m}_{c}' for c in CLASSES]].to_numpy(),y) for m in ['joint','context']}
        for name in ['ensemble','uniform',*MEMBERS,'market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);dm=loss-individual_loss(q,y);lo,hi=interval(dm,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),kl_market=kl(q,p).mean(),delta_market=dm.mean(),market_low=lo,market_high=hi)
            for c,cl in controls.items():
                delta=loss-cl;l,h=interval(delta,weeks);row.update({f'delta_{c}':delta.mean(),f'{c}_low':l,f'{c}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('validation_predictions',pd.concat(validations,ignore_index=True))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/market_opinion_pool.py','docs/market_opinion_pool_protocol.md','data/market_state_history.csv']
    paths += [f'results/{folder}/{file}' for folder in ['context_goal_state','expanded_market_teacher','dynamic_market','joint_goal_ranges'] for file in ['predictions.csv','validation_predictions.csv']]
    paths+=['results/dynamic_market/backbone_predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='7.1',protocol_commit='259be3c',n_matches=len(pred),members=MEMBERS,primary_model='ensemble',
        current_fixture_prices_used=False,upstream_validation_is_not_independent_holdout=True,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
