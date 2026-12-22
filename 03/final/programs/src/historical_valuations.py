"""Dated player valuations of past typical XIs, without current lineup inputs."""
import json
from collections import defaultdict,deque
from types import SimpleNamespace
import numpy as np
import pandas as pd
from adjusted_players import load
from advanced_experiment import probabilities
from dynamic_xg_experiment import build_ratings,COLUMNS
from experiment import ROOT,CLASSES
from import_lineups import CACHE,KEYS,digest
from lineup_change_experiment import typical,fit_score
from lineup_strong_experiment import split
from market_gap_experiment import MARKET,score_probs
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before
from multihorizon_experiment import forecast
from transfer_experiment import new_classifier

SOURCE='https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/player_valuations.csv.gz'
SOURCE_HASH='608e32e5ad2231074f3505c469ad727be66d7e6efda6af918afd85379439631d'
NAMES=['log_total','mean_log','coverage','age']
FEATURES=[f'value_{kind}_{agg}' for kind in NAMES for agg in ['diff','mean']]+['home_value_roster_known','away_value_roster_known']


def lookup(history,player,cutoff):
    entry=history.get(player)
    if entry is None:return None
    dates,values=entry;index=np.searchsorted(dates,np.datetime64(cutoff),side='left')-1
    if index<0:return None
    return float(values[index]),pd.Timestamp(dates[index])


def build(data,starters,valuations,lag):
    histories={int(p):(g.date.to_numpy(),g.market_value_in_eur.to_numpy())
               for p,g in valuations.sort_values('date').groupby('player_id')}
    recent=defaultdict(lambda:deque(maxlen=5));rows=[]
    for date,day in data.groupby('date',sort=True):
        pending=[]
        for r in day.itertuples():
            row={k:getattr(r,k) for k in KEYS};values=[]
            for side,club in [('home',r.home_club_id),('away',r.away_club_id)]:
                squad=typical(recent[club]);known=squad is not None
                row[f'{side}_value_roster_known']=known
                observed=[lookup(histories,p,date-pd.Timedelta(days=lag)) for p in squad] if known else []
                amounts=np.array([v[0]/1e6 if v is not None else 0 for v in observed])
                valid=[v for v in observed if v is not None]
                age=np.mean([min((date-v[1]).days,730) for v in valid]) if valid else 730.
                values.append(np.array([np.log1p(amounts.sum()),np.log1p(amounts).mean() if known else 0.,len(valid)/11,age]))
            for i,kind in enumerate(NAMES):
                row[f'value_{kind}_diff']=values[0][i]-values[1][i]
                row[f'value_{kind}_mean']=(values[0][i]+values[1][i])/2
            rows.append(row)
            h=starters.get((r.game_id,r.home_club_id),[]);a=starters.get((r.game_id,r.away_club_id),[])
            valid=len(h)==len(set(h))==11 and len(a)==len(set(a))==11 and not(set(h)&set(a))
            pending.extend([(r.home_club_id,h if valid else None),(r.away_club_id,a if valid else None)])
        for club,squad in pending:recent[club].append(squad)
    return pd.DataFrame(rows)


def tune(fit,val,columns):
    y=encode(val);rows=[];chosen=[]
    for family,grid in [('C',[.01,.1,1.]),('alpha',[.01,.1,1.])]:
        candidates=[]
        for value in grid:
            if family=='C':p=probabilities(new_classifier(value).fit(fit[columns],fit.target),val[columns])
            else:p=score_probs(fit_score(fit,columns,value),val)
            candidates.append((individual_loss(p,y).mean(),value,p))
        best=min(candidates,key=lambda r:r[:2]);chosen.append(best)
        rows.extend(dict(parameter=family,value=v,validation_log_loss=l,selected=v==best[1]) for l,v,_ in candidates)
    (__,c,lp),(__,a,sp)=chosen
    weights=[(individual_loss((1-w)*lp+w*sp,y).mean(),w) for w in [0.,.25,.5,.75,1.]]
    _,w=min(weights)
    rows.extend(dict(parameter='score_weight',value=v,validation_log_loss=l,selected=v==w) for l,v in weights)
    return c,a,w,rows


def main():
    out=ROOT/'results/historical_valuations';out.mkdir(parents=True,exist_ok=True)
    path=CACHE/'player_valuations.csv.gz'
    if digest(path)!=SOURCE_HASH:raise ValueError('Valuation snapshot hash mismatch')
    v=pd.read_csv(path,usecols=['player_id','date','market_value_in_eur'],parse_dates=['date'])
    raw=len(v)
    if v.isna().any().any() or (v.market_value_in_eur<0).any():raise ValueError('Invalid valuations')
    if v.duplicated(['player_id','date']).any():raise ValueError('Duplicate valuation dates')
    data,starters=load()
    features={lag:build(data,starters,v,lag) for lag in [30,90]}
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    forecasts=[];tuning=[];fits=[];selection=[]
    for s in settings.itertuples():
        base=data.merge(build_ratings(data,s.eta),on=KEYS,validate='one_to_one')
        frames={lag:base.merge(f,on=KEYS,validate='one_to_one') for lag,f in features.items()}
        fit,val,test=split(frames[30],s.season)
        c,a,w,rows=tune(fit,val,COLUMNS+FEATURES)
        tuning.extend(dict(season=s.season,**r) for r in rows)
        selection.append(dict(season=s.season,C=c,alpha=a,score_weight=w))
        for name,lag,params in [('valuation_selected',30,SimpleNamespace(C=c,alpha=a,score_weight=w)),
                                ('valuation_fixed',30,s),('lag90_fixed',90,s)]:
            frame=frames[lag];test=frame[frame.season==s.season]
            for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
                cutoff=month.start_time;train=training_before(frame,cutoff)
                p=forecast(train,batch,COLUMNS+FEATURES,params)
                part=batch[KEYS+['target']].copy().assign(model=name);part[CLASSES]=p;forecasts.append(part)
                fits.append(dict(season=s.season,model=name,month=str(month),cutoff=str(cutoff.date()),
                    train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch)))
        print('completed',s.season,selection[-1],flush=True)
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    pred=control[KEYS+['target']+MARKET+[f'monthly_{c}' for c in CLASSES]].copy()
    long=pd.concat(forecasts,ignore_index=True)
    for name in ['valuation_selected','valuation_fixed','lag90_fixed']:
        part=long[long.model==name][KEYS+['target']+CLASSES].rename(columns={c:f'{name}_{c}' for c in CLASSES})
        pred=pred.merge(part,on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{l}',g) for l,g in pred.groupby('league')],
                    *[(f'season:{s}',g) for s,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        market=g[MARKET].to_numpy();base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy()
        for name in ['valuation_selected','valuation_fixed','lag90_fixed','monthly','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);dm=loss-individual_loss(market,y);lo,hi=interval(dm,weeks)
            db=loss-individual_loss(base,y);bl,bh=interval(db,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_market=dm.mean(),market_low=lo,market_high=hi,
                delta_base=db.mean(),base_low=bl,base_high=bh,point_market_level=bool(dm.mean()<=0),historical_market_criterion=bool(hi<=0)))
    metrics=pd.DataFrame(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shown=metrics[(metrics.scope=='all') & (metrics.model!='market')]
    x=shown.delta_market.to_numpy();fig,ax=plt.subplots(figsize=(9,4))
    ax.errorbar(x,range(len(shown)),xerr=[x-shown.market_low.to_numpy(),shown.market_high.to_numpy()-x],fmt='o',capsize=4)
    ax.axvline(0,color='black',lw=1);ax.set_yticks(range(len(shown)),shown.model)
    ax.set_xlabel('Log loss gap to early market; 95% weekly interval')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    for name,frame in [('predictions',pred),('metrics',metrics),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits)),
                       ('features_lag30',features[30]),('features_lag90',features[90])]:frame.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    paths=['src/historical_valuations.py','docs/historical_valuations_protocol.md','data/enriched_matches.csv',
        'data/lineup_manifest.json','results/monthly_adaptation/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.4',protocol_commit='77740c1',run_date='2026-11-29',
        source=SOURCE,source_sha256=SOURCE_HASH,source_rows=raw,source_max_date=str(v.date.max().date()),
        current_lineup_used=False,market_used_for_fit_or_selection=False,n_matches=len(pred),
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':main()
