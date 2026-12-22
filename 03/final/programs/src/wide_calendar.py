"""An independent cross-league Elo using a broader, dated match calendar."""
import json
from collections import defaultdict,deque
from types import SimpleNamespace
import numpy as np
import pandas as pd
from adjusted_players import load
from dynamic_xg_experiment import build_ratings,COLUMNS
from experiment import ROOT,CLASSES
from historical_valuations import FEATURES as VALUE
from import_lineups import CACHE,KEYS,digest
from lineup_strong_experiment import split
from market_gap_experiment import MARKET
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before
from multihorizon_experiment import forecast

WIDE=['wide_elo_diff','wide_elo_mean','wide_log_history_min','wide_rest_diff','wide_cl90_diff']


def build(fixtures,games,k,home_advantage):
    state=defaultdict(lambda:1500.);count=defaultdict(int);last={};cl=defaultdict(deque);rows=[]
    fg={d:g for d,g in fixtures.groupby('date')};gg={d:g for d,g in games.groupby('date')}
    for date in sorted(set(fg)|set(gg)):
        for r in fg.get(date,pd.DataFrame()).itertuples():
            h,a=r.home_club_id,r.away_club_id
            for team in [h,a]:
                while cl[team] and (date-cl[team][0]).days>90:cl[team].popleft()
            rest=lambda team:min((date-last[team]).days,60) if team in last else 60
            rows.append({**{key:getattr(r,key) for key in KEYS},
                'wide_elo_diff':state[h]-state[a],'wide_elo_mean':(state[h]+state[a])/2,
                'wide_log_history_min':np.log1p(min(count[h],count[a])),
                'wide_rest_diff':rest(h)-rest(a),'wide_cl90_diff':len(cl[h])-len(cl[a])})
        deltas=defaultdict(float);updates=[]
        for r in gg.get(date,pd.DataFrame()).itertuples():
            h,a=r.home_club_id,r.away_club_id
            expected=1/(1+10**(-(state[h]-state[a]+home_advantage)/400))
            result=1. if r.home_club_goals>r.away_club_goals else .5 if r.home_club_goals==r.away_club_goals else 0.
            delta=k*(result-expected);deltas[h]+=delta;deltas[a]-=delta
            updates.append((h,a,r.competition_id=='CL'))
        for team,delta in deltas.items():state[team]+=delta
        for h,a,is_cl in updates:
            for team in [h,a]:
                count[team]+=1;last[team]=date
                if is_cl:cl[team].append(date)
    return pd.DataFrame(rows)


def main():
    out=ROOT/'results/wide_calendar';out.mkdir(parents=True,exist_ok=True)
    data,_=load()
    raw=pd.read_csv(CACHE/'games.csv.gz',parse_dates=['date'])
    games=raw[(raw.competition_type=='domestic_league')|
              ((raw.competition_id=='CL')&raw['round'].str.startswith('Group',na=False))].copy()
    games=games[games.date<=data.date.max()].copy()
    corrected=data.set_index('game_id').date
    mask=games.game_id.isin(corrected.index)
    games.loc[mask,'date']=games.loc[mask,'game_id'].map(corrected)
    if games.duplicated('game_id').any():raise ValueError('Duplicated game IDs')
    if games[['date','home_club_id','away_club_id','home_club_goals','away_club_goals']].isna().any().any():raise ValueError('Missing games')
    values=pd.read_csv(ROOT/'results/historical_valuations/features_lag30.csv',parse_dates=['date'])
    data=data.merge(values,on=KEYS,validate='one_to_one')
    variants={(k,h):build(data,games,k,h) for k in [20,40,80] for h in [60,80,100]}
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    selected={r['season']:SimpleNamespace(**{p:r[p] for p in ['C','alpha','score_weight']})
              for r in json.loads((ROOT/'results/historical_valuations/selection.json').read_text())}
    tuning=[];fits=[];predictions=[];chosen_features=[]
    for s in settings.itertuples():
        base=data.merge(build_ratings(data,s.eta),on=KEYS,validate='one_to_one');choices=[]
        for (k,h),f in variants.items():
            frame=base.merge(f,on=KEYS,validate='one_to_one');fit,val,_=split(frame,s.season)
            p=forecast(fit,val,COLUMNS+VALUE+WIDE,selected[s.season])
            choices.append((individual_loss(p,encode(val)).mean(),k,h))
        _,k,h=min(choices)
        tuning.extend(dict(season=s.season,K=kk,H=hh,validation_log_loss=l,selected=kk==k and hh==h) for l,kk,hh in choices)
        frame=base.merge(variants[k,h],on=KEYS,validate='one_to_one');test=frame[frame.season==s.season]
        chosen_features.append(test[KEYS+WIDE].assign(K=k,H=h))
        for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
            cutoff=month.start_time;train=training_before(frame,cutoff)
            p=forecast(train,batch,COLUMNS+VALUE+WIDE,selected[s.season])
            part=batch[KEYS+['target']].copy();part[[f'wide_{c}' for c in CLASSES]]=p;predictions.append(part)
            fits.append(dict(season=s.season,month=str(month),cutoff=str(cutoff.date()),train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch),K=k,H=h))
        print(s.season,'K',k,'H',h,flush=True)
    pred=pd.concat(predictions,ignore_index=True)
    control=pd.read_csv(ROOT/'results/historical_valuations/predictions.csv',parse_dates=['date'])
    pred=pred.merge(control[KEYS+['target']+MARKET+[f'{name}_{c}' for name in ['monthly','valuation_selected'] for c in CLASSES]],on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],*[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy();market=g[MARKET].to_numpy()
        previous=g[[f'valuation_selected_{c}' for c in CLASSES]].to_numpy()
        for name in ['wide','valuation_selected','monthly','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);dm=loss-individual_loss(market,y);lo,hi=interval(dm,weeks)
            dv=loss-individual_loss(previous,y);vl,vh=interval(dv,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                delta_market=dm.mean(),market_low=lo,market_high=hi,delta_previous=dv.mean(),previous_low=vl,previous_high=vh))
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
    for name,frame in [('predictions',pred),('metrics',metrics),('features',pd.concat(chosen_features)),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits))]:frame.to_csv(out/f'{name}.csv',index=False)
    paths=['src/wide_calendar.py','docs/wide_calendar_protocol.md','results/historical_valuations/features_lag30.csv','results/historical_valuations/selection.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.5',protocol_commit='e5d2a25',run_date='2026-11-29',source_sha256=digest(CACHE/'games.csv.gz'),
        n_raw=len(raw),n_accepted_games=len(games),competitions=games.groupby('competition_type').size().to_dict(),n_matches=len(pred),market_used_for_fit_or_selection=False,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':main()
