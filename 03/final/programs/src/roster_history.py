"""Use only previous lineups and appearances, never the current announced XI."""
import json
from collections import defaultdict,deque
import numpy as np
import pandas as pd
from adjusted_players import load
from dynamic_xg_experiment import build_ratings,COLUMNS
from experiment import ROOT,CLASSES
from import_lineups import CACHE,KEYS,load_players,digest
from lineup_change_experiment import typical
from market_gap_experiment import MARKET
from monthly_adaptation import training_before
from multihorizon_experiment import forecast
from market_residual import encode,individual_loss,interval
from hierarchical_outcomes import components

FEATURES=[f'past_roster_{kind}_{aggregate}' for kind in ['production','residual','experience']
          for aggregate in ['diff','mean']]+['home_past_roster_known','away_past_roster_known']


def build(data,starters,appearances):
    minutes=defaultdict(float);production=defaultdict(float);residual=defaultdict(float);starts=defaultdict(float)
    history=defaultdict(lambda:deque(maxlen=5));rows=[]
    for date,day in data.groupby('date',sort=True):
        updates=[]
        for r in day.itertuples():
            row={k:getattr(r,k) for k in KEYS};values=[]
            for side,club in [('home',r.home_club_id),('away',r.away_club_id)]:
                squad=typical(history[club]);row[f'{side}_past_roster_known']=squad is not None
                values.append(np.array([np.mean([(90*production[p]+90)/(minutes[p]+450) for p in squad]),
                    np.mean([residual[p]/(starts[p]+10) for p in squad]),
                    np.mean([minutes[p]>=450 for p in squad])]) if squad else np.array([.2,0.,0.]))
            for i,kind in enumerate(['production','residual','experience']):
                row[f'past_roster_{kind}_diff']=values[0][i]-values[1][i]
                row[f'past_roster_{kind}_mean']=(values[0][i]+values[1][i])/2
            rows.append(row)
            # Current lineups enter only the update queue, after every feature on this date.
            h=starters.get((r.game_id,r.home_club_id),[]);a=starters.get((r.game_id,r.away_club_id),[])
            valid=len(h)==len(set(h))==11 and len(a)==len(set(a))==11 and not(set(h)&set(a))
            expectation=1/(1+10**(-(r.elo_diff+80)/400))
            score=1. if r.home_goals>r.away_goals else .5 if r.home_goals==r.away_goals else 0.
            updates.append((r,h if valid else None,a if valid else None,score-expectation))
        for r,h,a,delta in updates:
            for club,squad,change in [(r.home_club_id,h,delta),(r.away_club_id,a,-delta)]:
                history[club].append(squad)
                for p in squad or []:residual[p]+=change;starts[p]+=1
            for p,m,g in appearances.get(r.game_id,[]):minutes[p]+=m;production[p]+=g
    return pd.DataFrame(rows)


def main():
    out=ROOT/'results/roster_history';out.mkdir(parents=True,exist_ok=True)
    data,starters=load()
    source_dates=pd.read_csv(CACHE/'games.csv.gz',usecols=['game_id','date']).set_index('game_id').date
    data['source_date']=data.game_id.map(source_dates)
    _,appearances=load_players(CACHE,data.assign(date=data.date.dt.strftime('%Y-%m-%d')))
    features=build(data,starters,appearances)
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    forecasts=[];fits=[]
    for s in settings.itertuples():
        frame=data.merge(build_ratings(data,s.eta),on=KEYS,validate='one_to_one').merge(features,on=KEYS,validate='one_to_one')
        test=frame[frame.season==s.season]
        for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
            cutoff=month.start_time;train=training_before(frame,cutoff)
            assert train.date.max()<cutoff<=batch.date.min()
            p=forecast(train,batch,COLUMNS+FEATURES,s)
            part=batch[KEYS+['target','home_past_roster_known','away_past_roster_known']].copy()
            part[[f'roster_{c}' for c in CLASSES]]=p;forecasts.append(part)
            fits.append(dict(season=s.season,month=str(month),cutoff=str(cutoff.date()),
                train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch)))
        print('completed',s.season,flush=True)
    pred=pd.concat(forecasts,ignore_index=True)
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    pred=pred.merge(control[KEYS+['target']+MARKET+[f'monthly_{c}' for c in CLASSES]],on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],
                    *[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy();market=g[MARKET].to_numpy()
        md,mw=components(market,y)
        for name in ['roster','monthly','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);dm=loss-individual_loss(market,y);lo,hi=interval(dm,weeks)
            db=loss-individual_loss(base,y);bl,bh=interval(db,weeks);d,w=components(p,y)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_market=dm.mean(),market_low=lo,market_high=hi,
                delta_base=db.mean(),base_low=bl,base_high=bh,draw_gap=(d-md).mean(),winner_gap=(w-mw).mean(),
                point_market_level=bool(dm.mean()<=0),historical_market_criterion=bool(hi<=0)))
    metrics=pd.DataFrame(rows)
    for name,frame in [('predictions',pred),('metrics',metrics),('features',features),('fits',pd.DataFrame(fits))]:
        frame.to_csv(out/f'{name}.csv',index=False)
    paths=['src/roster_history.py','docs/roster_history_protocol.md','data/enriched_matches.csv','data/lineup_manifest.json',
        'src/adjusted_players.py','src/import_lineups.py','results/monthly_adaptation/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.3',protocol_commit='af1bda6',run_date='2026-11-22',n_matches=len(pred),
        current_lineup_used_for_features=False,market_used_for_fit=False,features=FEATURES,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':main()
