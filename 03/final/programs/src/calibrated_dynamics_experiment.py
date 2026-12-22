"""Calibrate latent price covariance on past innovations, then test structural corrections."""
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from calibrated_dynamics import history,scale_curve
from jump_goal_experiment import cache_job as uncalibrated_job,SOURCES as ORIGINAL_SOURCES
from division_market_experiment import cached_history,VARIANTS
from player_market import correct
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl

GRID=[dict(jump_std=0.,hazard=0.,family='gaussian')]+[dict(jump_std=j,hazard=h,family='mixture') for j in [.1,.25,.5] for h in [.02,.1]]
SOURCES=['src/calibrated_dynamics.py']+ORIGINAL_SOURCES


def run_job(job):
    started=time.perf_counter();cache=ROOT/'artifacts/models/calibrated_dynamics';cache.mkdir(parents=True,exist_ok=True)
    fingerprints={p:digest(ROOT/p) for p in SOURCES};curve_hash=digest(Path(job['curve'])) if job['mode']!='observer' else None
    key=hashlib.sha256(json.dumps(dict(job=job,curve=curve_hash,data=digest(ROOT/'data/division_market_matches.csv'),source=fingerprints,numpy=np.__version__,scipy=scipy.__version__),sort_keys=True).encode()).hexdigest()
    table=cache/f'{key}.csv';trace=cache/f'{key}_trace.csv';meta=cache/f'{key}.json';curve_path=cache/f'{key}_curve.csv'
    if not (table.exists() and trace.exists() and meta.exists() and (job['mode']!='observer' or curve_path.exists())):
        data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date'])
        schedule=pd.read_csv(job['curve']) if job['mode']!='observer' else None
        result,audit,records=history(data,job['config'],job['variant'],job['mode'],schedule,**job.get('jump',{}))
        result.to_csv(table,index=False);records.to_csv(trace,index=False)
        if job['mode']=='observer':scale_curve(records,data if job['variant']['include_lower'] else data[data.division==1]).to_csv(curve_path,index=False)
        meta.write_text(json.dumps(dict(audit=audit,job=job,elapsed_seconds=time.perf_counter()-started,source=fingerprints),indent=2)+'\n')
    return dict(table=str(table),trace=str(trace),meta=str(meta),curve=str(curve_path) if job['mode']=='observer' else job['curve'],key=key,job=job)


def table(item):return pd.read_csv(item['table'],parse_dates=['date'])


def main():
    out=ROOT/'results/calibrated_dynamics';out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);frame=data[data.focal].sort_values(['date','league','home','away']).reset_index(drop=True)
    frame['target']=np.where(frame.home_goals>frame.away_goals,'H',np.where(frame.home_goals==frame.away_goals,'D','A'))
    settings=json.loads((ROOT/'results/division_bridge/selection.json').read_text());observers=[];calibrated=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(run_job,dict(season=s['season'],config=s['state_config'],variant=VARIANTS[max(0,s['selection']['variant_index'])],mode='observer')) for s in settings]
        for future in as_completed(futures):
            item=future.result();observers.append(item);print('observer done',item['job']['season'],flush=True)
        futures=[]
        for observer in observers:
            for jump in GRID:futures.append(pool.submit(run_job,dict(season=observer['job']['season'],config=observer['job']['config'],variant=observer['job']['variant'],mode='calibrated',curve=observer['curve'],jump=jump)))
        for future in as_completed(futures):
            item=future.result();calibrated.append(item);print('calibrated filter',len(calibrated),21,item['job']['season'],item['job']['jump'],flush=True)
    old=pd.read_csv(ROOT/'results/transfer_shock/predictions.csv',parse_dates=['date']);oldval=pd.read_csv(ROOT/'results/transfer_shock/validation_predictions.csv',parse_dates=['date'])
    prices=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date']);frame=frame.merge(prices[KEYS+MARKET],on=KEYS,validate='one_to_one')
    outputs=[];validations=[];tuning=[];selections=[];audits=[];observer_audits=[];curves=[];states=[];traces=[];references=[];features=[];observer_traces=[];observer_states=[]
    for setting in settings:
        season=setting['season'];year=int(season[:4]);vm=(frame.season==f'{year-1}-{year}').to_numpy();tm=(frame.season==season).to_numpy()
        observer=next(o for o in observers if o['job']['season']==season);reference=frame[KEYS].merge(table(observer),on=KEYS,validate='one_to_one');rates=np.log(reference[['home_rate','away_rate']].to_numpy())
        variant=observer['job']['variant'];original,_,_=cached_history(data,setting['state_config'],variant,ROOT/'artifacts/models/division_bridge');original=frame[KEYS].merge(original,on=KEYS,validate='one_to_one')
        error=float(np.max(np.abs(reference[['state_A','state_D','state_H']].to_numpy()-original[['state_A','state_D','state_H']].to_numpy())));assert error<1e-10
        references.append(dict(test_season=season,n_matches=len(reference),max_probability_error=error))
        observer_traces.append(pd.read_csv(observer['trace']).assign(test_season=season));observer_states.append(reference.assign(test_season=season))
        observer_audits.extend(dict(test_season=season,**row) for row in json.loads(Path(observer['meta']).read_text())['audit']);curves.append(pd.read_csv(observer['curve']).assign(test_season=season))
        base=np.full((len(frame),3),np.nan);vp=frame.loc[vm,KEYS].merge(oldval[oldval.test_season==season],on=KEYS,validate='one_to_one');base[vm]=vp[['transfer_A','transfer_D','transfer_H']]
        tp=frame.loc[tm,KEYS].merge(old,on=KEYS,validate='one_to_one');base[tm]=tp[['transfer_A','transfer_D','transfer_H']]
        deltas=[];items=[];tables=[]
        for jump in GRID:
            item=next(o for o in calibrated if o['job']['season']==season and o['job']['jump']==jump);state=frame[KEYS].merge(table(item),on=KEYS,validate='one_to_one')
            deltas.append(np.log(state[['home_rate','away_rate']].to_numpy())-rates);items.append(item);tables.append(state)
            audits.extend(dict(test_season=season,**jump,**row) for row in json.loads(Path(item['meta']).read_text())['audit'])
        choices=[dict(candidate=-1,gain=0.,family='v12_identity',validation_log_loss=float(individual_loss(base[vm],encode(frame.loc[vm])).mean()))]
        for i,jump in enumerate(GRID):
            for gain in [.25,.5,1.]:
                p=correct(base[vm],rates[vm],deltas[i][vm],gain);choices.append(dict(candidate=i,gain=gain,**jump,validation_log_loss=float(individual_loss(p,encode(frame.loc[vm])).mean())))
        index=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);choice=choices[index];tuning.extend(dict(season=season,selected=i==index,**r) for i,r in enumerate(choices))
        selections.append(dict(season=season,validation_end=str(frame.loc[vm,'date'].max().date()),source_state_config=setting['state_config'],source_variant=variant,selection=choice))
        i=choice['candidate'];gain=choice['gain'];delta=deltas[i] if i>=0 else np.zeros_like(rates);dc=deltas[0] if i>=0 else np.zeros_like(rates);unc=np.zeros_like(rates)
        if i>0:
            job=dict(season=season,config=setting['state_config'],variant=variant,jump=GRID[i]);u=uncalibrated_job(job);u=frame[KEYS].merge(table(u),on=KEYS,validate='one_to_one');unc=np.log(u[['home_rate','away_rate']].to_numpy())-rates
        for role,k in [('gaussian_calibration_diagnostic',0)]+([('selected',i)] if i>=0 else []):
            traces.append(pd.read_csv(items[k]['trace']).assign(test_season=season,role=role,family=GRID[k]['family']))
        if i>=0:states.append(tables[i].assign(test_season=season,family=GRID[i]['family']))
        part=tp[KEYS+['target']+MARKET+['first5_season']].copy()
        for label,array in [('calibrated',correct(base[tm],rates[tm],delta[tm],gain)),('v12',base[tm]),('gaussian_control',correct(base[tm],rates[tm],dc[tm],gain)),('uncalibrated_control',base[tm].copy() if i<=0 else correct(base[tm],rates[tm],unc[tm],gain))]:part[[f'{label}_{c}' for c in CLASSES]]=array
        outputs.append(part);vp=vp[KEYS+['target']].copy().assign(test_season=season);vp[['calibrated_A','calibrated_D','calibrated_H']]=correct(base[vm],rates[vm],delta[vm],gain);validations.append(vp)
        feature=frame.loc[tm,KEYS].copy();feature[['source_home_lograte','source_away_lograte']]=rates[tm];feature[['home_lograte_delta','away_lograte_delta']]=delta[tm];feature['gain']=gain;feature['n_clipped_sides']=(np.abs(delta[tm])>.7).sum(1);features.append(feature)
        print('calibrated selection',season,choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198;metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',v) for s,v in pred.groupby('season')],*[(f'league:{s}',v) for s,v in pred.groupby('league')],('first5_season',pred[pred.first5_season])]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy();control={n:individual_loss(g[[f'{n}_{c}' for c in CLASSES]].to_numpy(),y) for n in ['v12','gaussian_control','uncalibrated_control']}
        for name in ['calibrated','v12','gaussian_control','uncalibrated_control','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy();assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);delta=loss-individual_loss(q,y);lo,hi=interval(delta,weeks);row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),kl_market=kl(q,p).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi)
            for label,c in control.items():
                d=loss-c;l,h=interval(d,weeks);row.update({f'delta_{label}':d.mean(),f'{label}_low':l,f'{label}_high':h})
            metrics.append(row)
    for name,t in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('validation_predictions',pd.concat(validations)),('tuning',pd.DataFrame(tuning)),('numerical_audit',pd.DataFrame(audits)),
        ('observer_audit',pd.DataFrame(observer_audits)),('observer_trace',pd.concat(observer_traces)),('observer_states',pd.concat(observer_states)),('scale_curve',pd.concat(curves)),('reference_replay',pd.DataFrame(references)),('trace',pd.concat(traces)),('features',pd.concat(features)),('states',pd.concat(states) if states else pd.DataFrame(columns=KEYS))]:t.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=SOURCES+['src/calibrated_dynamics_experiment.py','docs/calibrated_dynamics_protocol.md','data/division_market_matches.csv','results/transfer_shock/predictions.csv','results/transfer_shock/validation_predictions.csv','results/division_bridge/selection.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='13.1',protocol_commit='1be2498',n_matches=len(pred),n_observer_jobs=3,n_calibrated_jobs=21,current_fixture_prices_XI_goals_xg_used=False,
        independent_confirmation=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n');print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
