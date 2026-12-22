"""Chronological market-informed player corrections to the fixed v9 forecasts."""
import json
from itertools import product
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from player_market import load_rosters,roster_exposures,designs,fit,predict,correct
from division_market_experiment import cached_history,VARIANTS
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl
from hierarchical_outcomes import components

CONFIGS=[dict(player_alpha=a,half_life=h,roster=r) for a,h,r in product([1.,10.,100.],[365,1095],['last','mean5'])]


def prepare():
    fixtures,starters=load_rosters();exposures,coverage=roster_exposures(fixtures,starters)
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date'])
    focal=data[data.focal].copy();frame=fixtures[KEYS+['game_id','home_club_id','away_club_id']].merge(focal,on=KEYS,validate='one_to_one')
    assert len(frame)==6396
    return frame,exposures,coverage,data


def main():
    out=ROOT/'results/player_market';out.mkdir(parents=True,exist_ok=True)
    frame,exposures,coverage,data=prepare()
    design={r:designs(frame,exposures[r]) for r in ['actual','last','mean5']}
    no_player_design={r:designs(frame,exposures[r],False) for r in ['actual','last','mean5']}
    old=pd.read_csv(ROOT/'results/division_bridge/predictions.csv',parse_dates=['date'])
    oldval=pd.read_csv(ROOT/'results/division_bridge/validation_predictions.csv',parse_dates=['date'])
    settings=json.loads((ROOT/'results/division_bridge/selection.json').read_text())
    prices=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date'])
    frame=frame.merge(prices[KEYS+MARKET],on=KEYS,validate='one_to_one')
    frame['target']=np.where(frame.home_goals>frame.away_goals,'H',np.where(frame.home_goals==frame.away_goals,'D','A'))
    dates=frame.date.to_numpy().repeat(2);fits=[];tuning=[];selections=[];outputs=[];validations=[];aggregates=[]
    for setting in settings:
        season=setting['season'];year=int(season[:4]);validation=f'{year-1}-{year}'
        variant=VARIANTS[max(0,setting['selection']['variant_index'])]
        table,_,_=cached_history(data,setting['state_config'],variant,ROOT/'artifacts/models/division_bridge')
        table=frame[KEYS].merge(table,on=KEYS,validate='one_to_one')
        rates=np.log(table[['home_rate','away_rate']].to_numpy());targets=(frame[['market_log_home_rate','market_log_away_rate']].to_numpy()-rates).reshape(-1)
        vm=(frame.season==validation).to_numpy();tm=(frame.season==season).to_numpy();evaluate=vm|tm
        assert frame.loc[vm,'date'].max()<frame.loc[tm,'date'].min()
        baseline=np.full((len(frame),3),np.nan)
        vr=frame.loc[vm,KEYS].merge(oldval[oldval.test_season==season],on=KEYS,validate='one_to_one')
        tr=frame.loc[tm,KEYS].merge(old,on=KEYS,validate='one_to_one')
        baseline[vm]=vr[['bridge_A','bridge_D','bridge_H']];baseline[tm]=tr[['bridge_A','bridge_D','bridge_H']]
        innovations=np.zeros((len(CONFIGS),len(frame),2));controls=np.zeros_like(innovations)
        for month in sorted(frame.loc[evaluate,'date'].dt.to_period('M').unique()):
            cutoff=month.start_time;train=(frame.date<cutoff).to_numpy();test=evaluate&(frame.date.dt.to_period('M')==month).to_numpy()
            train_rows=np.flatnonzero(train.repeat(2));test_rows=np.flatnonzero(test.repeat(2));train_design=[design['actual'][i] for i in train_rows]
            for alpha,half_life in product([1.,10.,100.],[365,1095]):
                model,info=fit(train_design,targets[train_rows],dates[train_rows],cutoff,alpha,half_life)
                fits.append(dict(test_season=season,month=str(month),player_alpha=alpha,half_life=half_life,players=True,**info))
                for roster in ['last','mean5']:
                    i=CONFIGS.index(dict(player_alpha=alpha,half_life=half_life,roster=roster))
                    innovations[i,test]=predict(model,[design[roster][j] for j in test_rows])
            for half_life in [365,1095]:
                model,info=fit([no_player_design['actual'][i] for i in train_rows],targets[train_rows],dates[train_rows],cutoff,1.,half_life)
                fits.append(dict(test_season=season,month=str(month),player_alpha=0.,half_life=half_life,players=False,**info))
                for i,config in enumerate(CONFIGS):
                    if config['half_life']==half_life:controls[i,test]=predict(model,[no_player_design[config['roster']][j] for j in test_rows])
            print('player month',season,month,flush=True)
        choices=[dict(candidate=-1,gain=0.,validation_log_loss=float(individual_loss(baseline[vm],encode(frame.loc[vm])).mean()))]
        for i,config in enumerate(CONFIGS):
            for gain in [.25,.5,1.]:
                p=correct(baseline[vm],rates[vm],innovations[i,vm],gain)
                choices.append(dict(candidate=i,gain=gain,validation_log_loss=float(individual_loss(p,encode(frame.loc[vm])).mean()),**config))
        selected=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);choice=choices[selected]
        tuning.extend(dict(season=season,selected=i==selected,**r) for i,r in enumerate(choices))
        selections.append(dict(season=season,validation_end=str(frame.loc[vm,'date'].max().date()),source_state_config=setting['state_config'],source_variant=variant,selection=choice))
        index=choice['candidate'];gain=choice['gain']
        delta=innovations[index] if index>=0 else np.zeros_like(rates);control=controls[index] if index>=0 else np.zeros_like(rates)
        part=tr[KEYS+['target']+MARKET+['transfer_gate']].copy()
        part[['v9_A','v9_D','v9_H']]=baseline[tm]
        part[['player_A','player_D','player_H']]=correct(baseline[tm],rates[tm],delta[tm],gain)
        part[['no_player_A','no_player_D','no_player_H']]=correct(baseline[tm],rates[tm],control[tm],gain)
        outputs.append(part)
        vp=vr[KEYS+['target']].copy().assign(test_season=season);vp[['player_A','player_D','player_H']]=correct(baseline[vm],rates[vm],delta[vm],gain);validations.append(vp)
        feature=frame.loc[tm,KEYS].copy();feature[['home_state_lograte','away_state_lograte']]=rates[tm]
        feature[['home_player_innovation','away_player_innovation']]=delta[tm];feature[['home_control_innovation','away_control_innovation']]=control[tm]
        feature['gain']=gain;feature['clipped_home']=np.abs(delta[tm,0])>.7;feature['clipped_away']=np.abs(delta[tm,1])>.7
        aggregates.append(feature)
        print('player selection',season,choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198;metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',v) for s,v in pred.groupby('season')],*[(f'league:{s}',v) for s,v in pred.groupby('league')],('transition',pred[pred.transfer_gate]),('established',pred[~pred.transfer_gate])]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy();q=g[MARKET].to_numpy();md,mw=components(q,y)
        controls={name:individual_loss(g[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y) for name in ['v9','no_player']}
        for name in ['player','v9','no_player','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);d,w=components(p,y);delta=loss-individual_loss(q,y);lo,hi=interval(delta,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                kl_market=kl(q,p).mean(),delta_market=delta.mean(),market_low=lo,market_high=hi,draw_gap=(d-md).mean(),winner_gap=(w-mw).mean())
            for label,c in controls.items():
                dm=loss-c;l,h=interval(dm,weeks);row.update({f'delta_{label}':dm.mean(),f'{label}_low':l,f'{label}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits)),('coverage',coverage),
                       ('features',pd.concat(aggregates,ignore_index=True)),('validation_predictions',pd.concat(validations,ignore_index=True))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/player_market.py','src/player_market_experiment.py','docs/player_market_protocol.md','data/lineup_manifest.json','data/division_market_matches.csv',
           'results/division_bridge/predictions.csv','results/division_bridge/selection.json','results/division_bridge/validation_predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='10.0',protocol_commit='e61b3d5',n_matches=len(pred),current_XI_used=False,current_prices_used=False,
        independent_confirmation=False,sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
