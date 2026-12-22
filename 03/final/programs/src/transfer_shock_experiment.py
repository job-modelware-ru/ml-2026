"""Evaluate dated transfer-capital innovations over the frozen v11.1 baseline."""
import json
from itertools import product
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from transfer_shock import build_features,design,fit_head,predict_head
from player_market import correct
from division_market_experiment import cached_history,VARIANTS
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl

CONFIGS=[dict(lag=lag,half_life=half,alpha=alpha) for lag,half,alpha in product([7,30],[30,90],[10.,100.])]


def inputs():
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);focal=data[data.focal].sort_values(['date','league','home','away']).reset_index(drop=True)
    events=pd.read_csv(ROOT/'data/transfer_capital_events.csv',parse_dates=['available_at','announced','value_date'])
    capital=pd.read_csv(ROOT/'results/historical_valuations/features_lag30.csv',parse_dates=['date'])
    features={(lag,half):build_features(focal[KEYS],events,capital,lag,half) for lag,half in product([7,30],[30,90])}
    return data,focal,features


def main():
    out=ROOT/'results/transfer_shock';out.mkdir(parents=True,exist_ok=True)
    data,frame,features=inputs();frame['target']=np.where(frame.home_goals>frame.away_goals,'H',np.where(frame.home_goals==frame.away_goals,'D','A'))
    prices=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date']);frame=frame.merge(prices[KEYS+MARKET],on=KEYS,validate='one_to_one')
    old=pd.read_csv(ROOT/'results/aligned_exposure/predictions.csv',parse_dates=['date']);valold=pd.read_csv(ROOT/'results/aligned_exposure/validation_predictions.csv',parse_dates=['date'])
    settings=json.loads((ROOT/'results/division_bridge/selection.json').read_text());dates=frame.date.to_numpy().repeat(2)
    tuning=[];selections=[];outputs=[];validations=[];fits=[];aggregates=[]
    for setting in settings:
        season=setting['season'];year=int(season[:4]);vm=(frame.season==f'{year-1}-{year}').to_numpy();tm=(frame.season==season).to_numpy();evaluate=vm|tm
        variant=VARIANTS[max(0,setting['selection']['variant_index'])]
        state,_,_=cached_history(data,setting['state_config'],variant,ROOT/'artifacts/models/division_bridge');state=frame[KEYS].merge(state,on=KEYS,validate='one_to_one')
        rates=np.log(state[['home_rate','away_rate']].to_numpy());target=(frame[['market_log_home_rate','market_log_away_rate']].to_numpy()-rates).reshape(-1)
        base=np.full((len(frame),3),np.nan)
        vp=frame.loc[vm,KEYS].merge(valold[valold.test_season==season],on=KEYS,validate='one_to_one');base[vm]=vp[['projection_A','projection_D','projection_H']]
        tp=frame.loc[tm,KEYS].merge(old,on=KEYS,validate='one_to_one');base[tm]=tp[['projection_A','projection_D','projection_H']]
        x={key:design(f,rates) for key,f in features.items()};control_x=design(features[7,30],rates,False)
        innovations=np.zeros((len(CONFIGS),len(frame),2));control={a:np.zeros((len(frame),2)) for a in [10.,100.]}
        for month in sorted(frame.loc[evaluate,'date'].dt.to_period('M').unique()):
            cutoff=month.start_time;train=(frame.date<cutoff).to_numpy();test=evaluate&(frame.date.dt.to_period('M')==month).to_numpy()
            ti=np.flatnonzero(train.repeat(2));ei=np.flatnonzero(test.repeat(2))
            for i,config in enumerate(CONFIGS):
                rows=x[config['lag'],config['half_life']];model,info=fit_head(rows.iloc[ti],target[ti],dates[ti],cutoff,config['alpha'])
                innovations[i,test]=predict_head(model,rows.iloc[ei]);fits.append(dict(test_season=season,month=str(month),transfers=True,**config,**info))
            for alpha in control:
                model,info=fit_head(control_x.iloc[ti],target[ti],dates[ti],cutoff,alpha)
                control[alpha][test]=predict_head(model,control_x.iloc[ei]);fits.append(dict(test_season=season,month=str(month),transfers=False,lag=0,half_life=0,alpha=alpha,**info))
        choices=[dict(candidate=-1,gain=0.,validation_log_loss=float(individual_loss(base[vm],encode(frame.loc[vm])).mean()))]
        for i,config in enumerate(CONFIGS):
            for gain in [.25,.5,1.]:
                p=correct(base[vm],rates[vm],innovations[i,vm],gain)
                choices.append(dict(candidate=i,gain=gain,**config,validation_log_loss=float(individual_loss(p,encode(frame.loc[vm])).mean())))
        index=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);choice=choices[index]
        tuning.extend(dict(season=season,selected=i==index,**r) for i,r in enumerate(choices));selections.append(dict(season=season,validation_end=str(frame.loc[vm,'date'].max().date()),source_state_config=setting['state_config'],source_variant=variant,selection=choice))
        i=choice['candidate'];gain=choice['gain'];delta=innovations[i] if i>=0 else np.zeros_like(rates);dc=control[choice['alpha']] if i>=0 else np.zeros_like(rates)
        p=correct(base[tm],rates[tm],delta[tm],gain);pc=correct(base[tm],rates[tm],dc[tm],gain)
        part=tp[KEYS+['target']+MARKET].copy();flags=features[7,30]
        part['transfer_exposed_lag7']=flags.loc[tm,'transfer_exposed'].to_numpy();part['first5_season']=(flags.loc[tm,['home_season_count','away_season_count']].min(axis=1)<5).to_numpy()
        for label,array in [('transfer',p),('v111',base[tm]),('no_transfer',pc)]:part[[f'{label}_{c}' for c in CLASSES]]=array
        outputs.append(part);vp=vp[KEYS+['target']].copy().assign(test_season=season);vp[['transfer_A','transfer_D','transfer_H']]=correct(base[vm],rates[vm],delta[vm],gain);validations.append(vp)
        agg=frame.loc[tm,KEYS].copy();agg[['home_state_lograte','away_state_lograte']]=rates[tm];agg[['home_innovation','away_innovation']]=delta[tm];agg[['control_home_innovation','control_away_innovation']]=dc[tm]
        agg['gain']=gain;agg['n_clipped_sides']=(np.abs(delta[tm])>.7).sum(axis=1);aggregates.append(agg)
        print('transfer selection',season,choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198;metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',v) for s,v in pred.groupby('season')],*[(f'league:{s}',v) for s,v in pred.groupby('league')],('first5_season',pred[pred.first5_season]),('transfer_exposed_lag7',pred[pred.transfer_exposed_lag7])]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy();controls={name:individual_loss(g[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y) for name in ['v111','no_transfer']}
        for name in ['transfer','v111','no_transfer','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy();assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);delta=loss-individual_loss(q,y);lo,hi=interval(delta,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),kl_market=kl(q,p).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi)
            for label,c in controls.items():
                d=loss-c;l,h=interval(d,weeks);row.update({f'delta_{label}':d.mean(),f'{label}_low':l,f'{label}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits)),('features',pd.concat(aggregates)),('validation_predictions',pd.concat(validations))]:table.to_csv(out/f'{name}.csv',index=False)
    for (lag,half),f in features.items():f.to_csv(out/f'inputs_lag{lag}_half{half}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/import_transfer_announcements.py','src/transfer_shock.py','src/transfer_shock_experiment.py','docs/transfer_shock_protocol.md','data/transfer_capital_events.csv',
           'data/transfer_announcement_audit.csv','data/transfer_capital_manifest.json','results/historical_valuations/features_lag30.csv','results/aligned_exposure/predictions.csv','results/aligned_exposure/validation_predictions.csv','results/division_bridge/selection.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='12.0',protocol_commit='9bdfc73',protocol_count_amendment='560bb05',n_matches=len(pred),current_fixture_prices_XI_goals_xg_used=False,
        first_publication_or_registration_verified=False,independent_confirmation=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
