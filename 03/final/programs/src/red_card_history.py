"""Keep all outcomes but remove recorded-red-card matches from past xG updates."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from adjusted_players import load
from dynamic_xg_experiment import build_ratings,COLUMNS,RATINGS
from enriched_features_experiment import all_league_features,load_enriched
from experiment import ROOT,CLASSES
from historical_valuations import FEATURES as VALUE
from import_lineups import CACHE,KEYS,digest
from market_gap_experiment import MARKET
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before
from multihorizon_experiment import forecast
from wide_calendar import build,WIDE


def card_audit(data):
    ids=set(data.game_id);parts=[]
    for chunk in pd.read_csv(CACHE/'appearances.csv.gz',usecols=['game_id','player_id','player_club_id','red_cards'],chunksize=250000):
        parts.append(chunk[chunk.game_id.isin(ids)])
    apps=pd.concat(parts,ignore_index=True)
    if apps.duplicated(['game_id','player_id']).any():raise ValueError('Duplicate appearances')
    if apps[['player_id','player_club_id','red_cards']].isna().any().any() or (apps.red_cards<0).any():raise ValueError('Invalid card records')
    clubs=data.set_index('game_id')[['home_club_id','away_club_id']]
    expected=apps.game_id.map(clubs.home_club_id).eq(apps.player_club_id)|apps.game_id.map(clubs.away_club_id).eq(apps.player_club_id)
    if not expected.all():raise ValueError('Unexpected appearance club')
    counts=apps.groupby(['game_id','player_club_id']).size().to_dict()
    reds=apps.groupby('game_id').red_cards.sum()
    audit=data[KEYS+['game_id']].copy()
    audit['home_appearances']=[counts.get((r.game_id,r.home_club_id),0) for r in data.itertuples()]
    audit['away_appearances']=[counts.get((r.game_id,r.away_club_id),0) for r in data.itertuples()]
    audit['recorded_red_cards']=audit.game_id.map(reds)
    audit['card_observed']=(audit.home_appearances>=11)&(audit.away_appearances>=11)&audit.recorded_red_cards.notna()
    audit['xg_update_allowed']=audit.card_observed & audit.recorded_red_cards.eq(0)
    return audit


def clean_features(raw,audit):
    masked=raw.merge(audit[KEYS+['xg_update_allowed']],on=KEYS,validate='one_to_one')
    masked.loc[~masked.xg_update_allowed,['home_xg','away_xg']]=np.nan
    return all_league_features(masked)


def main():
    out=ROOT/'results/red_card_history';out.mkdir(parents=True,exist_ok=True)
    data,_=load();raw=load_enriched();audit=card_audit(data)
    clean=clean_features(raw,audit)
    values=pd.read_csv(ROOT/'results/historical_valuations/features_lag30.csv',parse_dates=['date'])
    games=pd.read_csv(CACHE/'games.csv.gz',parse_dates=['date'])
    games=games[(games.competition_type=='domestic_league')|((games.competition_id=='CL')&games['round'].str.startswith('Group',na=False))].copy()
    games=games[games.date<=data.date.max()]
    corrections=data.set_index('game_id').date;mask=games.game_id.isin(corrections.index)
    games.loc[mask,'date']=games.loc[mask,'game_id'].map(corrections)
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    wide_settings=pd.read_csv(ROOT/'results/wide_calendar/fits.csv').drop_duplicates('season').set_index('season')
    regression={r['season']:SimpleNamespace(**{p:r[p] for p in ['C','alpha','score_weight']}) for r in json.loads((ROOT/'results/historical_valuations/selection.json').read_text())}
    forecasts=[];fits=[]
    for s in settings.itertuples():
        ws=wide_settings.loc[s.season]
        wide=build(data,games,int(ws.K),int(ws.H))
        regular=data.merge(build_ratings(data,s.eta),on=KEYS,validate='one_to_one')
        clean_rating=build_ratings(clean,s.eta)
        only=regular.drop(columns=RATINGS).merge(clean_rating,on=KEYS,validate='one_to_one')
        both=clean.merge(clean_rating,on=KEYS,validate='one_to_one')
        for name,frame in [('replay_v35',regular),('clean_ratings',only),('clean_both',both)]:
            frame=frame.merge(values,on=KEYS,validate='one_to_one').merge(wide,on=KEYS,validate='one_to_one')
            test=frame[frame.season==s.season]
            for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
                cutoff=month.start_time;train=training_before(frame,cutoff)
                p=forecast(train,batch,COLUMNS+VALUE+WIDE,regression[s.season])
                part=batch[KEYS+['target']].copy().assign(model=name);part[CLASSES]=p;forecasts.append(part)
                fits.append(dict(season=s.season,model=name,month=str(month),cutoff=str(cutoff.date()),train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch)))
        print('completed',s.season,flush=True)
    control=pd.read_csv(ROOT/'results/wide_calendar/predictions.csv',parse_dates=['date'])
    pred=control[KEYS+['target']+MARKET+[f'wide_{c}' for c in CLASSES]].copy()
    long=pd.concat(forecasts,ignore_index=True)
    for name in ['replay_v35','clean_ratings','clean_both']:
        part=long[long.model==name][KEYS+['target']+CLASSES].rename(columns={c:f'{name}_{c}' for c in CLASSES})
        pred=pred.merge(part,on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    np.testing.assert_allclose(pred[[f'replay_v35_{c}' for c in CLASSES]],pred[[f'wide_{c}' for c in CLASSES]],atol=1e-8)
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],*[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        market=g[MARKET].to_numpy();previous=g[[f'wide_{c}' for c in CLASSES]].to_numpy()
        for name in ['clean_both','clean_ratings','wide','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);dm=loss-individual_loss(market,y);lo,hi=interval(dm,weeks)
            dp=loss-individual_loss(previous,y);pl,ph=interval(dp,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                delta_market=dm.mean(),market_low=lo,market_high=hi,delta_previous=dp.mean(),previous_low=pl,previous_high=ph))
    metrics=pd.DataFrame(rows)
    coverage=audit.groupby(['league','season']).agg(n_matches=('game_id','size'),n_observed=('card_observed','sum'),n_clean=('xg_update_allowed','sum')).reset_index()
    for name,frame in [('predictions',pred),('metrics',metrics),('card_audit',audit),('coverage',coverage),('fits',pd.DataFrame(fits))]:frame.to_csv(out/f'{name}.csv',index=False)
    paths=['src/red_card_history.py','docs/red_card_history_protocol.md','data/enriched_matches.csv','results/wide_calendar/run.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.7',protocol_commit='7d54a7f',run_date='2026-11-29',n_matches=len(pred),
        source_sha256=digest(CACHE/'appearances.csv.gz'),market_used_for_fit=False,current_red_cards_used_for_prediction=False,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False));print(coverage.to_string(index=False))


if __name__=='__main__':main()
