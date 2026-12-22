"""Two-stage lagged availability -> minute shares -> historical price innovation."""
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
import sklearn
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from availability_projection import prepare,examples,fit_projection,projected,exposures_from_predictions
from player_market import roster_exposures,designs,fit,predict,correct
from division_market_experiment import cached_history,VARIANTS
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl


def prepare_projection():
    cache=ROOT/'artifacts/models/availability_projection';cache.mkdir(parents=True,exist_ok=True)
    source={p:digest(ROOT/p) for p in ['src/availability_projection.py','src/player_market.py','data/availability_manifest.json','data/lineup_manifest.json','src/import_lineups.py','data/enriched_matches.csv','data/confirmatory_matches.csv']}
    key=hashlib.sha256(json.dumps(dict(source=source,sklearn=sklearn.__version__),sort_keys=True).encode()).hexdigest();path=cache/f'{key}.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    fixtures,starters,minutes,statuses=prepare();frame=examples(fixtures,starters,minutes,statuses)
    exposure,_=roster_exposures(fixtures,starters);estimates={name:np.zeros(len(frame)) for name in ['history','availability']};fits=[]
    evaluate=frame.date>=pd.Timestamp('2021-07-01')
    for month in sorted(frame.loc[evaluate,'date'].dt.to_period('M').unique()):
        cutoff=month.start_time;train=frame[frame.date<cutoff];mask=evaluate&(frame.date.dt.to_period('M')==month);test=frame[mask]
        for name in estimates:
            model,info=fit_projection(train,cutoff,name=='availability');estimates[name][mask]=projected(model,test);fits.append(dict(month=str(month),model=name,**info))
        print('minute projection',month,len(train),len(test),flush=True)
    projected_exposures={name:exposures_from_predictions(frame,estimates[name],len(fixtures)) for name in estimates}
    rows=[]
    measured=evaluate&frame.target.notna()
    for (index,side),g in frame[measured].groupby(['fixture_index','side'],sort=False):
        row={**fixtures.loc[index,KEYS].to_dict(),'fixture_index':int(index),'side':side,'n_candidates':len(g),'known_target_minutes':float(90*g.target.sum()),
             'last_status_days_mean':float(g.days_since_status.mean()),'minute_average_mse':float(((g.minute_mean5-g.target)**2).mean())}
        for name in estimates:
            p=estimates[name][g.index];row.update({f'{name}_mse':float(((p-g.target)**2).mean()),f'{name}_mae':float(np.abs(p-g.target).mean()),f'{name}_raw_expected_minutes':float(90*p.sum())})
        rows.append(row)
    payload=(fixtures,exposure['actual'],projected_exposures,pd.DataFrame(rows),pd.DataFrame(fits))
    with path.open('wb') as f:pickle.dump(payload,f)
    return payload


def main():
    out=ROOT/'results/availability_projection';out.mkdir(parents=True,exist_ok=True)
    fixtures,actual,exposures,coverage,projection_fits=prepare_projection()
    actual_design=designs(fixtures,actual);inference={name:designs(fixtures,exposures[name]) for name in exposures}
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);focal=data[data.focal]
    frame=fixtures[KEYS].merge(focal,on=KEYS,validate='one_to_one');frame['target']=np.where(frame.home_goals>frame.away_goals,'H',np.where(frame.home_goals==frame.away_goals,'D','A'))
    v9=pd.read_csv(ROOT/'results/division_bridge/predictions.csv',parse_dates=['date']);v10=pd.read_csv(ROOT/'results/player_market/predictions.csv',parse_dates=['date'])
    val9=pd.read_csv(ROOT/'results/division_bridge/validation_predictions.csv',parse_dates=['date']);val10=pd.read_csv(ROOT/'results/player_market/validation_predictions.csv',parse_dates=['date'])
    dates=frame.date.to_numpy().repeat(2);settings=json.loads((ROOT/'results/division_bridge/selection.json').read_text());outputs=[];validations=[];tuning=[];selections=[];fits=[];aggregates=[]
    for setting in settings:
        season=setting['season'];year=int(season[:4]);vm=(frame.season==f'{year-1}-{year}').to_numpy();tm=(frame.season==season).to_numpy();evaluate=vm|tm
        variant=VARIANTS[max(0,setting['selection']['variant_index'])]
        state,_,_=cached_history(data,setting['state_config'],variant,ROOT/'artifacts/models/division_bridge');state=frame[KEYS].merge(state,on=KEYS,validate='one_to_one')
        rates=np.log(state[['home_rate','away_rate']].to_numpy());target=(frame[['market_log_home_rate','market_log_away_rate']].to_numpy()-rates).reshape(-1)
        b9=np.full((len(frame),3),np.nan);b10=np.full_like(b9,np.nan)
        b9[vm]=frame.loc[vm,KEYS].merge(val9[val9.test_season==season],on=KEYS,validate='one_to_one')[['bridge_A','bridge_D','bridge_H']]
        b10[vm]=frame.loc[vm,KEYS].merge(val10[val10.test_season==season],on=KEYS,validate='one_to_one')[['player_A','player_D','player_H']]
        test=frame.loc[tm,KEYS].merge(v9,on=KEYS,validate='one_to_one');b9[tm]=test[['bridge_A','bridge_D','bridge_H']]
        b10[tm]=frame.loc[tm,KEYS].merge(v10,on=KEYS,validate='one_to_one')[['player_A','player_D','player_H']]
        innovations={name:np.zeros((len(frame),2)) for name in exposures}
        for month in sorted(frame.loc[evaluate,'date'].dt.to_period('M').unique()):
            cutoff=month.start_time;train=(frame.date<cutoff).to_numpy();mask=evaluate&(frame.date.dt.to_period('M')==month).to_numpy()
            train_rows=np.flatnonzero(train.repeat(2));test_rows=np.flatnonzero(mask.repeat(2))
            model,info=fit([actual_design[i] for i in train_rows],target[train_rows],dates[train_rows],cutoff,1.,1095)
            fits.append(dict(test_season=season,month=str(month),**info))
            for name in innovations:innovations[name][mask]=predict(model,[inference[name][i] for i in test_rows])
        choices=[dict(source='v10_identity',gain=0.,validation_log_loss=float(individual_loss(b10[vm],encode(frame.loc[vm])).mean()))]
        for name in innovations:
            for gain in [.25,.5,1.]:
                p=correct(b9[vm],rates[vm],innovations[name][vm],gain)
                choices.append(dict(source=name,gain=gain,validation_log_loss=float(individual_loss(p,encode(frame.loc[vm])).mean())))
        index=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);choice=choices[index]
        tuning.extend(dict(season=season,selected=i==index,**r) for i,r in enumerate(choices));selections.append(dict(season=season,validation_end=str(frame.loc[vm,'date'].max().date()),source_state_config=setting['state_config'],source_variant=variant,selection=choice))
        gain=choice['gain'];name=choice['source']
        p=b10[tm] if not gain else correct(b9[tm],rates[tm],innovations[name][tm],gain)
        control=b10[tm] if not gain else correct(b9[tm],rates[tm],innovations['history'][tm],gain)
        pv=b10[vm] if not gain else correct(b9[vm],rates[vm],innovations[name][vm],gain)
        part=test[KEYS+['target']+MARKET+['transfer_gate']].copy()
        for label,array in [('projection',p),('v10',b10[tm]),('no_availability',control),('v9',b9[tm])]:part[[f'{label}_{c}' for c in CLASSES]]=array
        outputs.append(part);vp=frame.loc[vm,KEYS+['target']].copy().assign(test_season=season);vp[['projection_A','projection_D','projection_H']]=pv;validations.append(vp)
        features=frame.loc[tm,KEYS].copy();features[['home_state_lograte','away_state_lograte']]=rates[tm]
        for label,array in innovations.items():features[[f'{label}_home_innovation',f'{label}_away_innovation']]=array[tm]
        aggregates.append(features);print('projection selection',season,choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198;metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',v) for s,v in pred.groupby('season')],*[(f'league:{s}',v) for s,v in pred.groupby('league')],('transition',pred[pred.transfer_gate]),('established',pred[~pred.transfer_gate])]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy();controls={n:individual_loss(g[[f'{n}_{c}' for c in CLASSES]].to_numpy(),y) for n in ['v10','no_availability']}
        for name in ['projection','v10','no_availability','v9','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy();assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);delta=loss-individual_loss(q,y);lo,hi=interval(delta,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),kl_market=kl(q,p).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi)
            for label,c in controls.items():
                d=loss-c;l,h=interval(d,weeks);row.update({f'delta_{label}':d.mean(),f'{label}_low':l,f'{label}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits)),('projection_fits',projection_fits),
                       ('coverage',coverage),('features',pd.concat(aggregates)),('validation_predictions',pd.concat(validations))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/import_availability.py','src/availability_projection.py','src/availability_projection_experiment.py','docs/availability_projection_protocol.md',
           'data/availability_manifest.json','data/availability_audit.csv','results/player_market/predictions.csv','results/player_market/validation_predictions.csv','results/division_bridge/selection.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='11.0',protocol_commit='7930d10',n_matches=len(pred),current_status_used=False,current_XI_or_minutes_used=False,current_price_used=False,historical_publication_timestamp_verified=False,
        independent_confirmation=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
