"""Test extended market histories and cross-division transfers on frozen fixtures."""
import hashlib
import json
import numpy as np
import pandas as pd
import scipy
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from division_market_state import division_history,transition_flags
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl
from advanced_experiment import temperature_scale

VARIANTS=[dict(name='long_top',include_lower=False,division_gap=0.)]+[
    dict(name=f'long_both_gap{gap:g}',include_lower=True,division_gap=gap) for gap in [0.,.6,1.2]]


def cached_history(data,config,variant,cache):
    cache.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(data,index=True).values.tobytes()).hexdigest()
    source={p:digest(ROOT/p) for p in ['src/division_market_state.py','src/context_goal_state.py','src/joint_goal_state.py','src/advanced_experiment.py']}
    key=hashlib.sha256(json.dumps(dict(data=fingerprint,config=config,variant=variant,source=source,numpy=np.__version__,scipy=scipy.__version__),sort_keys=True).encode()).hexdigest()
    path=cache/f'{key}.csv';meta=cache/f'{key}.json'
    if path.exists() and meta.exists():
        table=pd.read_csv(path,parse_dates=['date']);extra=json.loads(meta.read_text());return table,extra['audit'],extra['transitions']
    table,audit,transitions=division_history(data,config,variant['division_gap'],variant['include_lower'])
    table.to_csv(path,index=False);meta.write_text(json.dumps(dict(audit=audit,transitions=transitions))+'\n')
    return table,audit,transitions


def apply(p,base,baseline,gate,weight,temperature,policy):
    combined=temperature_scale((1-weight)*base+weight*p,temperature)
    return np.where(gate[:,None],combined,baseline) if policy=='transition' else combined


def main():
    out=ROOT/'results/division_bridge';out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date'])
    data['target']=np.where(data.home_goals>data.away_goals,'H',np.where(data.home_goals==data.away_goals,'D','A'))
    focal=data[data.focal].copy();prices=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date'])
    focal=focal.merge(prices[KEYS+MARKET],on=KEYS,validate='one_to_one')
    base=pd.read_csv(ROOT/'results/dynamic_market/backbone_predictions.csv',parse_dates=['date'])
    focal=focal.merge(base,on=KEYS,how='left',validate='one_to_one')
    focal=focal.merge(transition_flags(data),on=KEYS,validate='one_to_one').sort_values(['date','league','home','away']).reset_index(drop=True)
    reference=pd.read_csv(ROOT/'results/predictive_goal/predictions.csv',parse_dates=['date'])
    validation_reference=pd.read_csv(ROOT/'results/predictive_goal/validation_predictions.csv',parse_dates=['date'])
    old_states=pd.read_csv(ROOT/'results/context_goal_state/states.csv',parse_dates=['date'])
    selections=json.loads((ROOT/'results/context_goal_state/selection.json').read_text())
    cache=ROOT/'artifacts/models/division_bridge';outputs=[];tuning=[];chosen=[];audit=[];transitions=[];saved_states=[];validations=[]
    fields=['process','market_noise','xg_weight','conversion_std','venue_std','goal_weight']
    for setting in selections:
        season=setting['season'];config={k:setting['policies']['context'][k] for k in fields}
        vm=(focal.season==setting['validation_season']).to_numpy();tm=(focal.season==season).to_numpy();val=focal.loc[vm];test=focal.loc[tm]
        assert val.date.max()<test.date.min()
        # Short top-only replay checks the extra global dimensions without new observations.
        replay,ra,rt=cached_history(data[data.focal],config,dict(name='short_top',include_lower=False,division_gap=0.),cache)
        control=replay.merge(old_states[old_states.test_season==season][KEYS+['state_A','state_D','state_H']],on=KEYS,validate='one_to_one',suffixes=('_replay','_old'))
        assert len(control)==1066
        np.testing.assert_allclose(control[[f'state_{c}_replay' for c in CLASSES]],control[[f'state_{c}_old' for c in CLASSES]],atol=1e-10,rtol=0)
        bv=val[[f'backbone_{c}' for c in CLASSES]].to_numpy();bt=test[[f'backbone_{c}' for c in CLASSES]].to_numpy()
        vr=val[KEYS+['target']].merge(validation_reference[validation_reference.test_season==season],on=KEYS+['target'],validate='one_to_one')
        tr=test[KEYS+['target']].merge(reference[KEYS+['target','predictive_A','predictive_D','predictive_H']],on=KEYS+['target'],validate='one_to_one')
        pv0=vr[['predictive_A','predictive_D','predictive_H']].to_numpy();pt0=tr[['predictive_A','predictive_D','predictive_H']].to_numpy()
        vg=val.transfer_gate.to_numpy();tg=test.transfer_gate.to_numpy();tables=[];probabilities=[]
        for variant in VARIANTS:
            table,a,t=cached_history(data,config,variant,cache)
            aligned=focal[KEYS].merge(table,on=KEYS,validate='one_to_one')
            tables.append(aligned);probabilities.append(aligned[['state_A','state_D','state_H']].to_numpy())
            audit.extend(dict(test_season=season,variant=variant['name'],**x) for x in a)
            transitions.extend(dict(test_season=season,variant=variant['name'],**x) for x in t)
            print('bridge history',season,variant['name'],'teams',sum(x['n_teams'] for x in a),flush=True)
        probabilities=np.array(probabilities)
        choices=[dict(variant='v8_fallback',variant_index=-1,policy='baseline',weight=0.,temperature=1.,
                      validation_log_loss=float(individual_loss(pv0,encode(val)).mean()))]
        for i,variant in enumerate(VARIANTS):
            for policy in ['all','transition']:
                for temperature in [.95,1.]:
                    for weight in [0.,.25,.5,.75,1.]:
                        p=apply(probabilities[i,vm],bv,pv0,vg,weight,temperature,policy)
                        choices.append(dict(variant=variant['name'],variant_index=i,policy=policy,weight=weight,temperature=temperature,
                                            validation_log_loss=float(individual_loss(p,encode(val)).mean())))
        index=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);choice=choices[index]
        tuning.extend(dict(season=season,selected=i==index,**r) for i,r in enumerate(choices))
        chosen.append(dict(season=season,validation_end=str(val.date.max().date()),state_config=config,selection=choice))
        if choice['variant_index']<0:
            p=pt0;pv=pv0;control_no_lower=pt0;pure=pt0;table=tables[0]
        else:
            i=choice['variant_index'];w=choice['weight'];temperature=choice['temperature'];policy=choice['policy']
            p=apply(probabilities[i,tm],bt,pt0,tg,w,temperature,policy)
            pv=apply(probabilities[i,vm],bv,pv0,vg,w,temperature,policy)
            control_no_lower=apply(probabilities[0,tm],bt,pt0,tg,w,temperature,policy)
            pure=probabilities[i,tm];table=tables[i]
        part=test[KEYS+['target']+MARKET+['cold_start','promoted_start','transfer_gate','old_history_min']].copy()
        for name,array in [('bridge',p),('v8',pt0),('no_lower_control',control_no_lower),('pure_selected',pure)]:part[[f'{name}_{c}' for c in CLASSES]]=array
        # Non-selected source sensitivities remain explicitly diagnostic.
        for i,variant in enumerate(VARIANTS):
            part[[f'{variant["name"]}_{c}' for c in CLASSES]]=temperature_scale((1-setting['policies']['context']['weight'])*bt+setting['policies']['context']['weight']*probabilities[i,tm],.95)
        outputs.append(part);saved_states.append(table.loc[tm].assign(test_season=season,selected_variant=choice['variant']))
        vp=val[KEYS+['target']].copy().assign(test_season=season);vp[['bridge_A','bridge_D','bridge_H']]=pv;validations.append(vp)
        print('bridge selection',season,choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198;metrics=[]
    scopes=[('all',pred),*[(f'season:{s}',g) for s,g in pred.groupby('season')],*[(f'league:{s}',g) for s,g in pred.groupby('league')],
            ('transition',pred[pred.transfer_gate]),('established',pred[~pred.transfer_gate]),('cold_start',pred[pred.cold_start])]
    names=['bridge','v8','no_lower_control','pure_selected',*[v['name'] for v in VARIANTS],'market']
    for scope,g in scopes:
        if not len(g):continue
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        controls={name:individual_loss(g[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y) for name in ['v8','no_lower_control']}
        for name in names:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);delta=loss-individual_loss(q,y);lo,hi=interval(delta,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                kl_market=kl(q,p).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi)
            for control,c in controls.items():
                d=loss-c;l,h=interval(d,weeks);row.update({f'delta_{control}':d.mean(),f'{control}_low':l,f'{control}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('states',pd.concat(saved_states,ignore_index=True)),
                        ('numerical_audit',pd.DataFrame(audit)),('transitions',pd.DataFrame(transitions)),('validation_predictions',pd.concat(validations,ignore_index=True))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    paths=['src/division_market_state.py','src/division_market_experiment.py','src/import_division_market.py','docs/division_bridge_protocol.md',
           'data/division_market_matches.csv','data/division_market_manifest.json','results/context_goal_state/selection.json','results/predictive_goal/predictions.csv',
           'results/predictive_goal/validation_predictions.csv','results/dynamic_market/backbone_predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='9.0',protocol_commit='ef45b14',protocol_amendment='51563a9',n_matches=len(pred),
        primary_model='bridge',current_fixture_prices_or_results_used=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
