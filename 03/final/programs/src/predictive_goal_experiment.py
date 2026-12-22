"""Select predictive uncertainty on the preceding season, with a v7 fallback."""
import hashlib
import json
import numpy as np
import pandas as pd
import scipy
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from joint_goal_experiment import load_data
from predictive_goal import collect_moments,distribution
from advanced_experiment import temperature_scale
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl

MODES=[dict(scale=0.,add_noise=False)]+[dict(scale=s,add_noise=n) for s in [.02,.1,.5,1.] for n in [False,True]]


def moments(data,config):
    cache=ROOT/'artifacts/models/predictive_goal';cache.mkdir(parents=True,exist_ok=True)
    cols=KEYS+['home_xg','away_xg','home_goals','away_goals','market_log_home_rate','market_log_away_rate','inverse_valid']
    data_hash=hashlib.sha256(pd.util.hash_pandas_object(data[cols],index=True).values.tobytes()).hexdigest()
    source={p:digest(ROOT/p) for p in ['src/predictive_goal.py','src/context_goal_state.py','src/joint_goal_state.py','src/advanced_experiment.py']}
    key=hashlib.sha256(json.dumps(dict(config=config,data=data_hash,source=source,numpy=np.__version__,scipy=scipy.__version__),sort_keys=True).encode()).hexdigest()
    path=cache/f'{key}.csv'
    if path.exists():table=pd.read_csv(path,parse_dates=['date'])
    else:table=collect_moments(data,config);table.to_csv(path,index=False)
    return data[KEYS].merge(table,on=KEYS,validate='one_to_one')


def select(val,base,y,old_weight,noise,degree):
    probabilities=[distribution(val,**m,market_noise=noise,degree=degree) for m in MODES]
    point=temperature_scale((1-old_weight)*base+old_weight*probabilities[0],1.)
    rows=[dict(mode=0,scale=0.,add_noise=False,weight=old_weight,temperature=1.,fallback=True,
               validation_log_loss=float(individual_loss(point,y).mean()))]
    for i,(mode,p) in enumerate(zip(MODES,probabilities)):
        for temperature in [.95,1.,1.05]:
            for weight in [0.,.25,.5,.75,1.]:
                q=temperature_scale((1-weight)*base+weight*p,temperature)
                rows.append(dict(mode=i,**mode,weight=weight,temperature=temperature,fallback=False,
                                 validation_log_loss=float(individual_loss(q,y).mean())))
    index=min(range(len(rows)),key=lambda i:rows[i]['validation_log_loss'])
    return rows,index,probabilities


def main():
    out=ROOT/'results/predictive_goal';out.mkdir(parents=True,exist_ok=True)
    data=load_data();backbone=pd.read_csv(ROOT/'results/dynamic_market/backbone_predictions.csv',parse_dates=['date'])
    data=data.merge(backbone,on=KEYS,how='left',validate='one_to_one')
    settings=json.loads((ROOT/'results/context_goal_state/selection.json').read_text())
    previous=pd.read_csv(ROOT/'results/context_goal_state/predictions.csv',parse_dates=['date'])
    val_previous=pd.read_csv(ROOT/'results/context_goal_state/validation_predictions.csv',parse_dates=['date'])
    outputs=[];tuning=[];selections=[];numerical=[];saved_moments=[];validation=[]
    fields=['process','market_noise','xg_weight','conversion_std','venue_std','goal_weight']
    for selection in settings:
        season=selection['season'];old=selection['policies']['context'];config={k:old[k] for k in fields}
        table=moments(data,config);vm=(data.season==selection['validation_season']).to_numpy();tm=(data.season==season).to_numpy()
        val=data.loc[vm];test=data.loc[tm];mv=table.loc[vm];mt=table.loc[tm]
        assert val.date.max()<test.date.min()
        bv=val[[f'backbone_{c}' for c in CLASSES]].to_numpy();bt=test[[f'backbone_{c}' for c in CLASSES]].to_numpy()
        for mask,base,reference in [(vm,bv,val_previous[val_previous.test_season==season]),(tm,bt,previous[previous.season==season])]:
            control=data.loc[mask,KEYS+['target']].copy()
            p=distribution(table.loc[mask],0.,False,config['market_noise'])
            control[[f'replay_{c}' for c in CLASSES]]=(1-old['weight'])*base+old['weight']*p
            checked=control.merge(reference[KEYS+['target']+[f'context_{c}' for c in CLASSES]],on=KEYS+['target'],validate='one_to_one')
            assert len(checked)==1066
            np.testing.assert_allclose(checked[[f'replay_{c}' for c in CLASSES]],checked[[f'context_{c}' for c in CLASSES]],atol=1e-10,rtol=0)
        degree=9;precision_fallback=False
        for degree,next_degree in [(9,13),(13,17),(17,25),(25,33)]:
            rows,index,probabilities=select(mv,bv,encode(val),old['weight'],config['market_noise'],degree)
            chosen=rows[index]
            higher=distribution(mv,chosen['scale'],chosen['add_noise'],config['market_noise'],next_degree)
            difference=np.abs(higher-probabilities[chosen['mode']])
            maximum=float(difference.max())
            numerical.append(dict(season=season,phase='validation',degree=degree,check_degree=next_degree,max_probability_difference=maximum,
                                  mean_probability_difference=float(difference.mean()),scale=chosen['scale'],weight=chosen['weight']))
            print('predictive validation',season,degree,'max delta',maximum,'selection',chosen,flush=True)
            if maximum<=1e-4:break
        else:index=0;chosen=rows[0];precision_fallback=True
        for i,row in enumerate(rows):tuning.append(dict(season=season,degree=degree,selected=i==index,**row))
        selections.append(dict(season=season,validation_end=str(val.date.max().date()),state_configuration=config,degree=degree,
                               selection=chosen,precision_fallback=precision_fallback))
        p=distribution(mt,chosen['scale'],chosen['add_noise'],config['market_noise'],degree)
        check_degree={9:13,13:17,17:25,25:33}[degree]
        high=distribution(mt,chosen['scale'],chosen['add_noise'],config['market_noise'],check_degree)
        difference=np.abs(high-p)
        numerical.append(dict(season=season,phase='test',degree=degree,check_degree=check_degree,max_probability_difference=float(difference.max()),
            mean_probability_difference=float(difference.mean()),scale=chosen['scale'],weight=chosen['weight']))
        point=distribution(mt,0.,False,config['market_noise'],degree)
        part=test[KEYS+['target']+MARKET].copy()
        for name,q in [('predictive',temperature_scale((1-chosen['weight'])*bt+chosen['weight']*p,chosen['temperature'])),
                       ('point_control',temperature_scale((1-chosen['weight'])*bt+chosen['weight']*point,chosen['temperature'])),
                       ('pure_predictive',p)]:part[[f'{name}_{c}' for c in CLASSES]]=q
        outputs.append(part);saved_moments.append(mt.assign(test_season=season))
        vp=val[KEYS+['target']].copy().assign(test_season=season)
        vp[[f'predictive_{c}' for c in CLASSES]]=temperature_scale((1-chosen['weight'])*bv+chosen['weight']*probabilities[chosen['mode']],chosen['temperature'])
        validation.append(vp)
    pred=pd.concat(outputs,ignore_index=True).merge(previous[KEYS+['target']+[f'context_{c}' for c in CLASSES]],on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198;metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',g) for s,g in pred.groupby('season')],*[(f'league:{s}',g) for s,g in pred.groupby('league')]]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        controls={name:individual_loss(g[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y) for name in ['context','point_control']}
        for name in ['predictive','point_control','pure_predictive','context','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);dm=loss-individual_loss(q,y);lo,hi=interval(dm,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                kl_market=kl(q,p).mean(),delta_market=dm.mean(),market_low=lo,market_high=hi)
            for name_control,c in controls.items():
                delta=loss-c;l,h=interval(delta,weeks);row.update({f'delta_{name_control}':delta.mean(),f'{name_control}_low':l,f'{name_control}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('moments',pd.concat(saved_moments,ignore_index=True)),
                        ('numerical_audit',pd.DataFrame(numerical)),('validation_predictions',pd.concat(validation,ignore_index=True))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/predictive_goal.py','src/predictive_goal_experiment.py','src/context_goal_state.py','docs/predictive_goal_protocol.md',
           'data/enriched_matches.csv','data/market_implied_goals.csv','results/context_goal_state/selection.json','results/context_goal_state/predictions.csv',
           'results/context_goal_state/validation_predictions.csv','results/dynamic_market/backbone_predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='8.0',protocol_commit='a9866b2',protocol_amendment='88ae4bb',n_matches=len(pred),
        primary_model='predictive',current_fixture_observations_used=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
