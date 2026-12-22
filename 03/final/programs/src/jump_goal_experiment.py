"""Compare mixture shocks with matched diffuse adaptation on frozen historical fixtures."""
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from jump_goal_state import jump_history
from division_market_experiment import cached_history,VARIANTS
from player_market import correct
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl

GRID=[dict(jump_std=j,hazard=h,family=f) for j in [.1,.25,.5] for h in [.02,.1] for f in ['mixture','diffuse']]
SOURCES=['src/jump_goal_state.py','src/division_market_state.py','src/context_goal_state.py','src/joint_goal_state.py','src/dynamic_market_state.py','src/advanced_experiment.py']


def cache_job(job):
    started=time.perf_counter();cache=ROOT/'artifacts/models/jump_goal_state';cache.mkdir(parents=True,exist_ok=True)
    source={p:digest(ROOT/p) for p in SOURCES};key=hashlib.sha256(json.dumps(dict(job=job,data=digest(ROOT/'data/division_market_matches.csv'),source=source,numpy=np.__version__,scipy=scipy.__version__),sort_keys=True).encode()).hexdigest()
    table=cache/f'{key}.csv';trace=cache/f'{key}_trace.csv';meta=cache/f'{key}.json'
    if not (table.exists() and trace.exists() and meta.exists()):
        data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date'])
        result,audit,events=jump_history(data,job['config'],job['variant'],**job['jump'])
        result.to_csv(table,index=False);events.to_csv(trace,index=False)
        meta.write_text(json.dumps(dict(audit=audit,elapsed_seconds=time.perf_counter()-started,source=source,job=job),indent=2)+'\n')
    return dict(key=key,table=str(table),trace=str(trace),meta=str(meta),job=job)


def load_result(item):
    table=pd.read_csv(item['table'],parse_dates=['date']);info=json.loads(Path(item['meta']).read_text());return table,info


def main():
    out=ROOT/'results/jump_goal';out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);frame=data[data.focal].sort_values(['date','league','home','away']).reset_index(drop=True)
    frame['target']=np.where(frame.home_goals>frame.away_goals,'H',np.where(frame.home_goals==frame.away_goals,'D','A'))
    settings=json.loads((ROOT/'results/division_bridge/selection.json').read_text());jobs=[]
    for setting in settings:
        variant=VARIANTS[max(0,setting['selection']['variant_index'])]
        for jump in GRID+[dict(jump_std=0.,hazard=0.,family='identity')]:jobs.append(dict(season=setting['season'],config=setting['state_config'],variant=variant,jump=jump))
    completed=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(cache_job,job):job for job in jobs}
        for future in as_completed(futures):
            result=future.result();completed.append(result);job=result['job'];print('jump filter',len(completed),len(jobs),job['season'],job['jump'],flush=True)
    old=pd.read_csv(ROOT/'results/transfer_shock/predictions.csv',parse_dates=['date']);oldval=pd.read_csv(ROOT/'results/transfer_shock/validation_predictions.csv',parse_dates=['date'])
    prices=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date']);frame=frame.merge(prices[KEYS+MARKET],on=KEYS,validate='one_to_one')
    outputs=[];validations=[];tuning=[];selections=[];audits=[];states=[];traces=[];cache_manifest=[]
    for setting in settings:
        season=setting['season'];year=int(season[:4]);vm=(frame.season==f'{year-1}-{year}').to_numpy();tm=(frame.season==season).to_numpy()
        source=VARIANTS[max(0,setting['selection']['variant_index'])]
        original,_,_=cached_history(data,setting['state_config'],source,ROOT/'artifacts/models/division_bridge');original=frame[KEYS].merge(original,on=KEYS,validate='one_to_one')
        rates=np.log(original[['home_rate','away_rate']].to_numpy());probabilities=[];tables=[];items=[]
        reference=next(r for r in completed if r['job']['season']==season and r['job']['jump']['family']=='identity');replay,_=load_result(reference)
        replay=frame[KEYS].merge(replay,on=KEYS,validate='one_to_one');assert len(replay)==6396
        np.testing.assert_allclose(replay[['state_A','state_D','state_H']],original[['state_A','state_D','state_H']],atol=1e-10,rtol=0)
        base=np.full((len(frame),3),np.nan);vp=frame.loc[vm,KEYS].merge(oldval[oldval.test_season==season],on=KEYS,validate='one_to_one');base[vm]=vp[['transfer_A','transfer_D','transfer_H']]
        tp=frame.loc[tm,KEYS].merge(old,on=KEYS,validate='one_to_one');base[tm]=tp[['transfer_A','transfer_D','transfer_H']]
        for jump in GRID:
            item=next(r for r in completed if r['job']['season']==season and r['job']['jump']==jump);table,info=load_result(item);table=frame[KEYS].merge(table,on=KEYS,validate='one_to_one')
            probabilities.append(np.log(table[['home_rate','away_rate']].to_numpy())-rates);tables.append(table);items.append(item)
            audits.extend(dict(test_season=season,**jump,**row) for row in info['audit']);cache_manifest.append(dict(test_season=season,**jump,key=item['key'],elapsed_seconds=info['elapsed_seconds']))
        choices=[dict(candidate=-1,gain=0.,family='v12_identity',validation_log_loss=float(individual_loss(base[vm],encode(frame.loc[vm])).mean()))]
        for i,jump in enumerate(GRID):
            for gain in [.25,.5,1.]:
                p=correct(base[vm],rates[vm],probabilities[i][vm],gain);choices.append(dict(candidate=i,gain=gain,**jump,validation_log_loss=float(individual_loss(p,encode(frame.loc[vm])).mean())))
        chosen=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);choice=choices[chosen];tuning.extend(dict(season=season,selected=i==chosen,**r) for i,r in enumerate(choices))
        selections.append(dict(season=season,validation_end=str(frame.loc[vm,'date'].max().date()),source_state_config=setting['state_config'],source_variant=source,selection=choice))
        i=choice['candidate'];gain=choice['gain'];delta=probabilities[i] if i>=0 else np.zeros_like(rates)
        if i>=0:
            control_index=next(k for k,j in enumerate(GRID) if j['family']=='diffuse' and j['jump_std']==choice['jump_std'] and j['hazard']==choice['hazard']);dc=probabilities[control_index]
            for label,k in [('selected',i),('diffuse_control',control_index)]:
                trace=pd.read_csv(items[k]['trace']);traces.append(trace.assign(test_season=season,role=label,source_family=GRID[k]['family']))
            states.append(tables[i].assign(test_season=season,family=choice['family']))
        else:dc=np.zeros_like(rates)
        part=tp[KEYS+['target']+MARKET+['first5_season']].copy()
        for label,array in [('jump',correct(base[tm],rates[tm],delta[tm],gain)),('v12',base[tm]),('diffuse_control',correct(base[tm],rates[tm],dc[tm],gain))]:part[[f'{label}_{c}' for c in CLASSES]]=array
        outputs.append(part);vp=vp[KEYS+['target']].copy().assign(test_season=season);vp[['jump_A','jump_D','jump_H']]=correct(base[vm],rates[vm],delta[vm],gain);validations.append(vp)
        print('jump selection',season,choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198;metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',v) for s,v in pred.groupby('season')],*[(f'league:{s}',v) for s,v in pred.groupby('league')],('first5_season',pred[pred.first5_season])]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy();control={n:individual_loss(g[[f'{n}_{c}' for c in CLASSES]].to_numpy(),y) for n in ['v12','diffuse_control']}
        for name in ['jump','v12','diffuse_control','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy();assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);delta=loss-individual_loss(q,y);lo,hi=interval(delta,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),kl_market=kl(q,p).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi)
            for label,c in control.items():
                d=loss-c;l,h=interval(d,weeks);row.update({f'delta_{label}':d.mean(),f'{label}_low':l,f'{label}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('numerical_audit',pd.DataFrame(audits)),('cache_audit',pd.DataFrame(cache_manifest)),
        ('validation_predictions',pd.concat(validations)),('states',pd.concat(states) if states else pd.DataFrame(columns=KEYS)),('jump_trace',pd.concat(traces) if traces else pd.DataFrame(columns=['date','league','test_season','role']))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=SOURCES+['src/jump_goal_experiment.py','docs/jump_goal_protocol.md','data/division_market_matches.csv','results/transfer_shock/predictions.csv','results/transfer_shock/validation_predictions.csv','results/division_bridge/selection.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='13.0',protocol_commit='9d1999a',selection_amendment='56bf105',n_matches=len(pred),n_filter_jobs=len(jobs),n_adaptive_control_histories=36,
        current_fixture_prices_XI_goals_xg_used=False,independent_confirmation=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n');print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
