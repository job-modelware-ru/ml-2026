"""Audit known top/second-division price archives without altering focal data."""
import io
import json
import time
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import CACHE,KEYS,digest
from import_market_odds import ALIASES,download,SOURCE_ROOT
from import_market_teacher import EXTRA_ALIASES
from market_closing_history import CLOSING
from joint_goal_experiment import load_data
from market_implied_goals import inverse_market
from advanced_experiment import goal_probabilities

COUNTRIES={'epl':('E0','E1',20,24),'bundesliga':('D1','D2',18,18),'laliga':('SP1','SP2',20,22)}


def normalize(raw,league,season,division,code):
    required=['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR','B365A','B365D','B365H']
    if set(required)-set(raw):raise ValueError(f'{code} {season}: missing columns')
    exclusions=[];working=raw.copy();working['source_row']=np.arange(len(raw))+2
    home=working.HomeTeam.notna();away=working.AwayTeam.notna()
    goals=working[['FTHG','FTAG']].apply(pd.to_numeric,errors='coerce')
    completed=home&away&goals.notna().all(axis=1)&working.FTR.isin(['A','D','H'])
    if ((working.FTR.isin(['A','D','H']))&(~completed)).any():raise ValueError('Incomplete scored fixture')
    for r in working[~completed].itertuples():exclusions.append(dict(source_file=code,season=season,source_row=r.source_row,reason='not_completed_or_footer',home=str(r.HomeTeam),away=str(r.AwayTeam),date=str(r.Date)))
    working=working[completed].copy();goals=goals.loc[working.index]
    aliases={**ALIASES[league],**EXTRA_ALIASES[league]}
    frame=pd.DataFrame(dict(league=league,season=season,division=division,date=pd.to_datetime(working.Date,format='mixed',dayfirst=True,errors='coerce'),
        home=working.HomeTeam.str.strip().replace(aliases),away=working.AwayTeam.str.strip().replace(aliases),
        home_goals=goals.FTHG,away_goals=goals.FTAG,source_row=working.source_row))
    if frame.date.isna().any() or (frame[['home_goals','away_goals']]<0).any().any():raise ValueError('Invalid date/score')
    calculated=np.where(frame.home_goals>frame.away_goals,'H',np.where(frame.home_goals==frame.away_goals,'D','A'))
    if not np.array_equal(calculated,working.FTR.to_numpy()):raise ValueError('Score and FTR disagree')
    qearly=working[['B365A','B365D','B365H']].apply(pd.to_numeric,errors='coerce').to_numpy()
    early_valid=np.isfinite(qearly).all(axis=1)&(qearly>1).all(axis=1)
    close_cols=['B365CA','B365CD','B365CH']
    close=working.reindex(columns=close_cols).apply(pd.to_numeric,errors='coerce').to_numpy()
    close_valid=np.isfinite(close).all(axis=1)&(close>1).all(axis=1)
    odds=np.where(close_valid[:,None],close,qearly);valid=close_valid|early_valid
    p=np.full_like(odds,np.nan);p[valid]=1/odds[valid];p[valid]/=p[valid].sum(axis=1,keepdims=True)
    frame[['source_p_A','source_p_D','source_p_H']]=p
    frame['price_phase']=np.where(close_valid,'closing',np.where(early_valid,'early','missing'))
    frame['market_noise_multiplier']=np.where(close_valid,1.,1.5)
    administrative=pd.Series(False,index=frame.index)
    administrative_url={}
    if season=='2018-2019' and league=='laliga' and division==2:
        administrative=(frame.home.eq('Reus Deportiu')|frame.away.eq('Reus Deportiu'))&frame.date.ge('2019-01-19')
        administrative_url={i:'https://www.laliga.com/noticias/nota-informativa-164' for i in frame.index[administrative]}
    if season=='2018-2019' and league=='epl' and division==2:
        administrative=frame.home.eq('Bolton')&frame.away.eq('Brentford')
        administrative_url={i:'https://www.brentfordfc.com/en/news/5-moments-that-defined-april-and-may_394964' for i in frame.index[administrative]}
    for i,r in frame[administrative].iterrows():
        exclusions.append(dict(source_file=code,season=season,source_row=int(r.source_row),reason='verified_administrative_not_played',
                               home=r.home,away=r.away,date=str(r.date.date()),evidence_url=administrative_url[i]))
    frame=frame[~administrative].copy()
    expected_teams=COUNTRIES[league][2 if division==1 else 3]
    counts=pd.concat([frame.home,frame.away]).value_counts()
    regular=set(counts.head(expected_teams).index)
    outsiders=~frame.home.isin(regular)|~frame.away.isin(regular)
    for r in frame[outsiders].itertuples():exclusions.append(dict(source_file=code,season=season,source_row=r.source_row,reason='outside_regular_clubs',home=r.home,away=r.away,date=str(r.date.date())))
    frame=frame[~outsiders].sort_values(['date','home','away']).copy()
    duplicate=frame.duplicated(['home','away'],keep='first')
    for r in frame[duplicate].itertuples():exclusions.append(dict(source_file=code,season=season,source_row=r.source_row,reason='repeated_home_away_playoff',home=r.home,away=r.away,date=str(r.date.date())))
    frame=frame[~duplicate].copy()
    if frame.home.eq(frame.away).any():raise ValueError('Self fixture')
    nteams=len(set(frame.home)|set(frame.away));expected=expected_teams*(expected_teams-1)
    if nteams!=expected_teams or len(frame)>expected:raise ValueError(f'Unexpected regular calendar {code} {season}: {len(frame)} games {nteams} teams')
    frame['home_goals']=frame.home_goals.astype(int);frame['away_goals']=frame.away_goals.astype(int)
    frame['home_xg']=np.nan;frame['away_xg']=np.nan;frame['focal']=False;frame['source_file']=f'{season}/{code}'
    audit=dict(league=league,season=season,division=division,n_source=len(raw),n_regular=len(frame),expected_regular=expected,
               n_missing_fixtures=expected-len(frame),n_excluded=len(exclusions),n_missing_prices=int(frame.price_phase.eq('missing').sum()),
               n_early=int(frame.price_phase.eq('early').sum()),n_closing=int(frame.price_phase.eq('closing').sum()))
    return frame.drop(columns=['source_row']),audit,exclusions


def main():
    cache=CACHE/'division_market';cache.mkdir(parents=True,exist_ok=True)
    tables=[];audits=[];sources=[];exclusions=[]
    for year in range(2010,2025):
        season=f'{year}-{year+1}';folder=f'{year%100:02d}{(year+1)%100:02d}'
        for league,(top,lower,_,_) in COUNTRIES.items():
            for division,code in [(1,top),(2,lower)]:
                if division==1 and year>=2019:continue
                url=f'{SOURCE_ROOT}/{folder}/{code}.csv';path=cache/f'{folder}_{code}.csv'
                if path.exists():content=path.read_bytes()
                else:content=download(url);path.write_bytes(content);time.sleep(.25)
                try:raw=pd.read_csv(io.BytesIO(content),encoding='utf-8-sig');encoding='utf-8-sig'
                except UnicodeDecodeError:raw=pd.read_csv(io.BytesIO(content),encoding='cp1252');encoding='cp1252'
                frame,audit,dropped=normalize(raw,league,season,division,code)
                tables.append(frame);audits.append(audit);exclusions.extend(dropped)
                sources.append(dict(url=url,sha256=digest(path),bytes=len(content),encoding=encoding))
                print('imported',season,code,len(frame),'missing prices',audit['n_missing_prices'],flush=True)
    focal=load_data();prices=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date'])
    focal=focal.merge(prices[KEYS+CLOSING],on=KEYS,validate='one_to_one')
    focal=focal.rename(columns={c:f'source_p_{k}' for c,k in zip(CLOSING,CLASSES)})
    focal['division']=1;focal['focal']=True;focal['price_phase']='closing';focal['market_noise_multiplier']=1.;focal['source_file']='frozen_top_2019_2025'
    keep=KEYS+['division','home_goals','away_goals','home_xg','away_xg','source_p_A','source_p_D','source_p_H','price_phase','market_noise_multiplier','focal','source_file']
    combined=pd.concat([*(t[keep] for t in tables),focal[keep]],ignore_index=True).sort_values(['date','league','division','home','away']).reset_index(drop=True)
    if combined.duplicated(KEYS).any():raise ValueError('Duplicate cross-division fixture')
    membership=pd.concat([combined[['league','season','division','home']].rename(columns={'home':'team'}),combined[['league','season','division','away']].rename(columns={'away':'team'})])
    if (membership.groupby(['league','season','team']).division.nunique()>1).any():raise ValueError('Club belongs to multiple regular divisions in same season')
    inverse_cache={}
    previous=ROOT/'data/division_market_matches.csv'
    if previous.exists():
        # Reuse only the rowwise numerical inverse; all calendars/audits are rebuilt.
        for r in pd.read_csv(previous).query('inverse_valid').itertuples():
            q=[getattr(r,f'source_p_{c}') for c in CLASSES]
            if np.isfinite(q).all():
                inverse_cache[tuple(np.round(q,14))]=dict(market_log_home_rate=r.market_log_home_rate,market_log_away_rate=r.market_log_away_rate,
                    inverse_valid=True,inverse_probability_error=r.inverse_probability_error,inverse_evaluations=0)
    for r in focal.itertuples():
        key=tuple(round(getattr(r,f'source_p_{c}'),14) for c in CLASSES)
        inverse_cache[key]=dict(market_log_home_rate=r.market_log_home_rate,market_log_away_rate=r.market_log_away_rate,
            inverse_valid=r.inverse_valid,inverse_probability_error=r.inverse_probability_error,inverse_evaluations=0)
    inversions=[]
    for i,r in enumerate(combined.itertuples()):
        q=np.array([getattr(r,f'source_p_{c}') for c in CLASSES])
        if np.isfinite(q).all():
            key=tuple(np.round(q,14))
            if key not in inverse_cache:inverse_cache[key]=inverse_market(q)
            value=inverse_cache[key]
        else:value=dict(market_log_home_rate=np.nan,market_log_away_rate=np.nan,inverse_valid=False,inverse_probability_error=np.nan,inverse_evaluations=0)
        inversions.append(value)
        if (i+1)%5000==0:print('inverted',i+1,'/',len(combined),flush=True)
    combined=pd.concat([combined,pd.DataFrame(inversions)],axis=1)
    # Keep the six frozen focal histories bit-for-bit at the input precision.
    frozen_columns=KEYS+['market_log_home_rate','market_log_away_rate','inverse_valid','inverse_probability_error']
    frozen=focal[frozen_columns].set_index(KEYS)
    mask=combined.focal
    ix=pd.MultiIndex.from_frame(combined.loc[mask,KEYS])
    for c in frozen_columns[len(KEYS):]:combined.loc[mask,c]=frozen.loc[ix,c].to_numpy()
    valid=combined.inverse_valid
    reconstructed=goal_probabilities(np.exp(combined.loc[valid,'market_log_home_rate']),np.exp(combined.loc[valid,'market_log_away_rate']))
    error=np.max(np.abs(reconstructed-combined.loc[valid,['source_p_A','source_p_D','source_p_H']].to_numpy()),axis=1)
    if error.max()>1e-6:raise ValueError('Inversion roundtrip failed')
    combined.to_csv(ROOT/'data/division_market_matches.csv',index=False)
    pd.DataFrame(audits).to_csv(ROOT/'data/division_market_audit.csv',index=False)
    pd.DataFrame(exclusions,columns=['source_file','season','source_row','reason','home','away','date','evidence_url']).to_csv(ROOT/'data/division_market_exclusions.csv',index=False)
    missing=combined[combined.price_phase.eq('missing')][KEYS+['division','home_goals','away_goals','source_file']]
    missing.to_csv(ROOT/'data/division_market_missing_prices.csv',index=False)
    (ROOT/'data/division_market_manifest.json').write_text(json.dumps(dict(n_rows=len(combined),n_focal=int(combined.focal.sum()),
        n_new_rows=int((~combined.focal).sum()),n_sources=len(sources),sources=sources,n_missing_prices=len(missing),
        n_invalid_market=int((~combined.inverse_valid).sum()),max_inverse_error=float(error.max()),
        frozen_sha256={p:digest(ROOT/p) for p in ['data/enriched_matches.csv','data/market_state_history.csv','data/market_implied_goals.csv']},
        code_sha256=digest(ROOT/'src/import_division_market.py'),inverse_code_sha256=digest(ROOT/'src/market_implied_goals.py'),
        n_administrative_excluded=sum(e['reason']=='verified_administrative_not_played' for e in exclusions),
        purpose='private university historical match-prediction research'),indent=2)+'\n')
    print('completed import',len(combined),'focal',combined.focal.sum(),'missing prices',len(missing),flush=True)


if __name__=='__main__':main()
