"""Chronological test of a unified market/xG goal state and its xG ablation."""
import hashlib
import json
from itertools import product
import numpy as np
import pandas as pd
import scipy
from experiment import ROOT, CLASSES
from import_lineups import KEYS, digest
from market_residual import MARKET, encode, individual_loss, interval
from market_distillation import kl
from joint_goal_state import joint_history

GRID=[dict(process=q,market_noise=r,xg_weight=k) for q,r,k in
      product([.02,.05,.10],[.08,.20,.40],[0.,.5,2.,8.])]
BLEND=[0.,.25,.5,.75,1.]


def load_data():
    data=pd.read_csv(ROOT/'data/enriched_matches.csv',parse_dates=['date'])
    data['target']=np.where(data.home_goals>data.away_goals,'H',np.where(data.home_goals==data.away_goals,'D','A'))
    implied=pd.read_csv(ROOT/'data/market_implied_goals.csv',parse_dates=['date'])
    prices=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date'])
    data=data.merge(implied,on=KEYS,validate='one_to_one').merge(prices[KEYS+MARKET],on=KEYS,validate='one_to_one')
    return data.sort_values(['date','league','home','away']).reset_index(drop=True)


def select(variants,base,y,joint):
    rows=[]
    for index,(config,p) in enumerate(zip(GRID,variants)):
        if (config['xg_weight']>0)!=joint:continue
        for weight in BLEND:
            loss=individual_loss((1-weight)*base+weight*p,y).mean()
            rows.append(dict(candidate=index,weight=weight,validation_log_loss=float(loss),**config))
    best=min(range(len(rows)),key=lambda i:(rows[i]['validation_log_loss'],rows[i]['weight'],rows[i]['candidate']))
    for i,row in enumerate(rows):row['selected']=i==best
    return rows[best],rows


def all_candidates(data):
    cache=ROOT/'artifacts/models/joint_goal_state';cache.mkdir(parents=True,exist_ok=True)
    columns=KEYS+['home_xg','away_xg','market_log_home_rate','market_log_away_rate','inverse_valid']
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(data[columns],index=True).values.tobytes()).hexdigest()
    source={p:digest(ROOT/p) for p in ['src/joint_goal_state.py','src/dynamic_market_state.py','src/advanced_experiment.py']}
    variants=[];tables=[];audits=[]
    for config in GRID:
        key=hashlib.sha256(json.dumps(dict(config=config,data=fingerprint,source=source,numpy=np.__version__,scipy=scipy.__version__),sort_keys=True).encode()).hexdigest()
        path=cache/f'{key}.csv';meta=cache/f'{key}.json'
        if path.exists() and meta.exists():
            table=pd.read_csv(path,parse_dates=['date']);audit=json.loads(meta.read_text())
        else:
            table,audit=joint_history(data,**config,audit=True)
            table.to_csv(path,index=False);meta.write_text(json.dumps(audit)+'\n')
        aligned=data[KEYS].merge(table,on=KEYS,validate='one_to_one')
        variants.append(aligned[[f'state_{c}' for c in CLASSES]].to_numpy());tables.append(aligned)
        audits.extend(dict(**config,**a) for a in audit)
        print('joint candidate',len(variants),'/',len(GRID),config,flush=True)
    return np.array(variants),tables,audits


def main(expanded=False):
    out=ROOT/('results/joint_goal_ranges' if expanded else 'results/joint_goal_state');out.mkdir(parents=True,exist_ok=True)
    data=load_data()
    backbone=pd.read_csv(ROOT/'results/dynamic_market/backbone_predictions.csv',parse_dates=['date'])
    data=data.merge(backbone,on=KEYS,how='left',validate='one_to_one')
    variants,tables,audits=all_candidates(data)
    outputs=[];validation=[];tuning=[];selection=[];states=[]
    for season in ['2022-2023','2023-2024','2024-2025']:
        previous=f'{int(season[:4])-1}-{int(season[:4])}'
        vm=(data.season==previous).to_numpy();tm=(data.season==season).to_numpy()
        val=data.loc[vm];test=data.loc[tm];assert val.date.max()<test.date.min()
        bv=val[[f'backbone_{c}' for c in CLASSES]].to_numpy();bt=test[[f'backbone_{c}' for c in CLASSES]].to_numpy()
        chosen={}
        for name,is_joint in [('joint',True),('price_only',False)]:
            choice,rows=select(variants[:,vm],bv,encode(val),is_joint)
            chosen[name]=choice;tuning.extend(dict(season=season,policy=name,**r) for r in rows)
        main_choice=chosen['joint'];index=main_choice['candidate'];weight=main_choice['weight']
        control_index=GRID.index(dict(GRID[index],xg_weight=0.))
        selection.append(dict(season=season,validation_season=previous,validation_end=str(val.date.max().date()),
                              policies=chosen,controlled_no_xg_candidate=control_index))
        part=test[KEYS+['target']+MARKET+[f'backbone_{c}' for c in CLASSES]].copy()
        vpart=val[KEYS+['target']+MARKET].copy().assign(test_season=season)
        for name,choice in chosen.items():
            i,w=choice['candidate'],choice['weight']
            part[[f'{name}_{c}' for c in CLASSES]]=(1-w)*bt+w*variants[i,tm]
            vpart[[f'{name}_{c}' for c in CLASSES]]=(1-w)*bv+w*variants[i,vm]
        for name,p in [('pure_joint',variants[index,tm]),
                       ('controlled_no_xg',(1-weight)*bt+weight*variants[control_index,tm]),
                       ('pure_price',variants[chosen['price_only']['candidate'],tm])]:
            part[[f'{name}_{c}' for c in CLASSES]]=p
        states.append(tables[index].loc[tm].assign(test_season=season,**GRID[index],state_weight=weight))
        outputs.append(part);validation.append(vpart)
        print('joint selection',season,main_choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True)
    old=pd.read_csv(ROOT/'results/dynamic_market/predictions.csv',parse_dates=['date'])
    old=old[KEYS+['target']+[f'dynamic_{c}' for c in CLASSES]+[f'wide_{c}' for c in CLASSES]]
    old=old.rename(columns={f'dynamic_{c}':f'v5_{c}' for c in CLASSES})
    pred=pred.merge(old,on=KEYS+['target'],validate='one_to_one');assert len(pred)==3198
    metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',g) for s,g in pred.groupby('season')],*[(f'league:{s}',g) for s,g in pred.groupby('league')]]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        controls={name:individual_loss(g[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y)
                  for name in ['v5','controlled_no_xg','price_only','backbone']}
        for name in ['joint','pure_joint','price_only','controlled_no_xg','pure_price','backbone','v5','wide','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1)
            loss=individual_loss(p,y);dm=loss-individual_loss(q,y);lo,hi=interval(dm,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),kl_market=kl(q,p).mean(),probability_rmse=np.sqrt(((p-q)**2).mean()),
                delta_market=dm.mean(),market_low=lo,market_high=hi)
            for control,cl in controls.items():
                delta=loss-cl;low,high=interval(delta,weeks)
                row.update({f'delta_{control}':delta.mean(),f'{control}_low':low,f'{control}_high':high})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),
                        ('states',pd.concat(states,ignore_index=True)),('selection_audit',pd.DataFrame(selection).drop(columns='policies')),
                        ('numerical_audit',pd.DataFrame(audits)),('validation_predictions',pd.concat(validation,ignore_index=True))]:
        table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    paths=['src/joint_goal_state.py','src/joint_goal_experiment.py','src/market_implied_goals.py',
           'docs/joint_goal_state_protocol.md','data/market_implied_goals.csv','data/market_implied_goals_manifest.json',
           'data/enriched_matches.csv','data/market_state_history.csv','results/dynamic_market/backbone_predictions.csv',
           'results/dynamic_market/predictions.csv']
    if expanded:paths+=['src/joint_goal_ranges.py','docs/joint_goal_range_protocol.md']
    (out/'run.json').write_text(json.dumps(dict(protocol='6.1' if expanded else '6.0',protocol_commit='a6940d5' if expanded else 'af746b3',primary_model='joint',n_matches=len(pred),
        current_fixture_prices_or_xg_used=False,n_candidates=len(GRID),sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
