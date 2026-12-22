"""Past-only test of team conversion residuals and venue effects."""
import hashlib
import json
from itertools import product
import numpy as np
import pandas as pd
import scipy
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl
from joint_goal_experiment import load_data
from context_goal_state import context_history

GRID=[dict(process=q,market_noise=r,xg_weight=x,conversion_std=c,venue_std=v,goal_weight=g)
      for (q,r),x,c,v,g in product([(.02,.04),(.10,.08),(.40,.20)],[.5,2.],[0.,.05,.15],[0.,.15],[0.,.5])]
BLEND=[0.,.25,.5,.75,1.]


def candidates(data):
    cache=ROOT/'artifacts/models/context_goal_state';cache.mkdir(parents=True,exist_ok=True)
    cols=KEYS+['home_xg','away_xg','home_goals','away_goals','market_log_home_rate','market_log_away_rate','inverse_valid']
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(data[cols],index=True).values.tobytes()).hexdigest()
    sources={p:digest(ROOT/p) for p in ['src/context_goal_state.py','src/joint_goal_state.py','src/dynamic_market_state.py','src/advanced_experiment.py']}
    probabilities=[];tables=[];audits=[]
    for config in GRID:
        key=hashlib.sha256(json.dumps(dict(data=fingerprint,source=sources,config=config,numpy=np.__version__,scipy=scipy.__version__),sort_keys=True).encode()).hexdigest()
        path=cache/f'{key}.csv';meta=cache/f'{key}.json'
        if path.exists() and meta.exists():table=pd.read_csv(path,parse_dates=['date']);audit=json.loads(meta.read_text())
        else:
            table,audit=context_history(data,**config,audit=True)
            table.to_csv(path,index=False);meta.write_text(json.dumps(audit)+'\n')
        table=data[KEYS].merge(table,on=KEYS,validate='one_to_one')
        tables.append(table);probabilities.append(table[[f'state_{c}' for c in CLASSES]].to_numpy())
        audits.extend(dict(**config,**a) for a in audit)
        print('context candidate',len(tables),'/',len(GRID),config,flush=True)
    return np.array(probabilities),tables,audits


def choose(variants,base,y,conversion):
    rows=[]
    for i,(config,p) in enumerate(zip(GRID,variants)):
        if (config['conversion_std']>0)!=conversion:continue
        for w in BLEND:
            score=individual_loss((1-w)*base+w*p,y).mean()
            rows.append(dict(candidate=i,weight=w,validation_log_loss=float(score),**config))
    index=min(range(len(rows)),key=lambda i:(rows[i]['validation_log_loss'],rows[i]['weight'],rows[i]['candidate']))
    for i,row in enumerate(rows):row['selected']=i==index
    return rows[index],rows


def main():
    out=ROOT/'results/context_goal_state';out.mkdir(parents=True,exist_ok=True)
    data=load_data();backbone=pd.read_csv(ROOT/'results/dynamic_market/backbone_predictions.csv',parse_dates=['date'])
    data=data.merge(backbone,on=KEYS,how='left',validate='one_to_one')
    variants,tables,audits=candidates(data)
    outputs=[];validation=[];tuning=[];selections=[];states=[]
    for season in ['2022-2023','2023-2024','2024-2025']:
        previous=f'{int(season[:4])-1}-{int(season[:4])}'
        vm=(data.season==previous).to_numpy();tm=(data.season==season).to_numpy();val=data.loc[vm];test=data.loc[tm]
        assert val.date.max()<test.date.min()
        bv=val[[f'backbone_{c}' for c in CLASSES]].to_numpy();bt=test[[f'backbone_{c}' for c in CLASSES]].to_numpy()
        selected={}
        for name,conversion in [('context',True),('no_conversion',False)]:
            config,rows=choose(variants[:,vm],bv,encode(val),conversion);selected[name]=config
            tuning.extend(dict(season=season,policy=name,**r) for r in rows)
        primary=selected['context'];index=primary['candidate'];w=primary['weight']
        control={name:GRID.index(dict(GRID[index],**change)) for name,change in [
            ('controlled_no_conversion',dict(conversion_std=0.)),('controlled_no_venue',dict(venue_std=0.)),('controlled_no_goals',dict(goal_weight=0.))]}
        selections.append(dict(season=season,validation_season=previous,validation_end=str(val.date.max().date()),policies=selected,controls=control))
        part=test[KEYS+['target']+MARKET+[f'backbone_{c}' for c in CLASSES]].copy();vp=val[KEYS+['target']+MARKET].copy().assign(test_season=season)
        for name,config in selected.items():
            i,weight=config['candidate'],config['weight']
            part[[f'{name}_{c}' for c in CLASSES]]=(1-weight)*bt+weight*variants[i,tm]
            vp[[f'{name}_{c}' for c in CLASSES]]=(1-weight)*bv+weight*variants[i,vm]
        part[[f'pure_context_{c}' for c in CLASSES]]=variants[index,tm]
        for name,i in control.items():part[[f'{name}_{c}' for c in CLASSES]]=(1-w)*bt+w*variants[i,tm]
        outputs.append(part);validation.append(vp);states.append(tables[index].loc[tm].assign(test_season=season,**GRID[index],state_weight=w))
        print('selected context',season,primary,flush=True)
    pred=pd.concat(outputs,ignore_index=True)
    for folder,prefix,label in [('joint_goal_ranges','joint','v6'),('dynamic_market','dynamic','v5')]:
        old=pd.read_csv(ROOT/f'results/{folder}/predictions.csv',parse_dates=['date'])
        old=old[KEYS+['target']+[f'{prefix}_{c}' for c in CLASSES]].rename(columns={f'{prefix}_{c}':f'{label}_{c}' for c in CLASSES})
        pred=pred.merge(old,on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    names=['context','pure_context','no_conversion','controlled_no_conversion','controlled_no_venue','controlled_no_goals','backbone','v6','v5','market']
    metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',g) for s,g in pred.groupby('season')],*[(f'league:{s}',g) for s,g in pred.groupby('league')]]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        controls={name:individual_loss(g[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y) for name in ['v6','controlled_no_conversion','controlled_no_venue','controlled_no_goals']}
        for name in names:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1)
            loss=individual_loss(p,y);dm=loss-individual_loss(q,y);low,high=interval(dm,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                kl_market=kl(q,p).mean(),delta_market=dm.mean(),market_low=low,market_high=high)
            for control,cl in controls.items():
                delta=loss-cl;lo,hi=interval(delta,weeks);row.update({f'delta_{control}':delta.mean(),f'{control}_low':lo,f'{control}_high':hi})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('states',pd.concat(states,ignore_index=True)),
                        ('numerical_audit',pd.DataFrame(audits)),('validation_predictions',pd.concat(validation,ignore_index=True))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/context_goal_state.py','src/context_goal_experiment.py','docs/context_goal_protocol.md','data/enriched_matches.csv',
           'data/market_implied_goals.csv','data/market_state_history.csv','results/dynamic_market/backbone_predictions.csv','results/joint_goal_ranges/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='7.0',protocol_commit='4c6aa65',primary_model='context',n_matches=len(pred),n_candidates=len(GRID),
        current_fixture_prices_xg_goals_used=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
