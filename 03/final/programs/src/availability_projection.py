"""Forecast player minute shares from past usage and lagged status events only."""
from collections import defaultdict,deque
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from experiment import ROOT
from import_lineups import CACHE,KEYS,digest
from player_market import load_rosters,valid_squads
from import_availability import LOCAL,STATUSES

BASE=['n_observations','minute_mean5','minute_mean20','minute_last','start_mean5','start_mean20','days_since_play','days_since_club_game','n_candidates']
STATUS=['days_since_status','status_unknown']+[f'status_{s}' for s in STATUSES]


def load_minutes(fixtures):
    ids=set(fixtures.game_id);manifest=json.loads((ROOT/'data/lineup_manifest.json').read_text())
    if digest(CACHE/'appearances.csv.gz')!=manifest['sources']['appearances.csv.gz']['sha256']:raise ValueError('Changed appearance source')
    parts=[c[c.game_id.isin(ids)] for c in pd.read_csv(CACHE/'appearances.csv.gz',usecols=['game_id','player_id','player_club_id','minutes_played'],chunksize=250000)]
    apps=pd.concat(parts,ignore_index=True)
    if apps.duplicated(['game_id','player_id']).any():raise ValueError('Duplicate minutes')
    return {(int(game),int(club)):{int(r.player_id):float(r.minutes_played) for r in g.itertuples() if np.isfinite(r.minutes_played)} for (game,club),g in apps.groupby(['game_id','player_club_id'])}


def examples(fixtures,starters,minutes,status_events):
    pool=defaultdict(set);member={};usage=defaultdict(lambda:deque(maxlen=20));starts=defaultdict(lambda:deque(maxlen=20));lastplay={};lastclub={};laststatus={}
    records=[];updates=[]
    for date,day in fixtures.groupby('date',sort=True):
        updates=[]
        for index,r in day.iterrows():
            h,a=valid_squads(r,starters)
            for side,club,xi in [('home',int(r.home_club_id),h),('away',int(r.away_club_id),a)]:
                app=minutes.get((int(r.game_id),club),{});complete=len(app)>=11 and sum(app.values())>=900 and xi is not None
                for p in sorted(pool[club]):
                    past=np.array(usage[(club,p)]);ss=np.array(starts[(club,p)]);status,seen=laststatus.get((club,p),(None,None))
                    row=dict(fixture_index=int(index),game_id=int(r.game_id),club_id=club,player_id=p,date=date,side=side,
                        target=min(1.,max(0.,app.get(p,0.)/90)) if complete else np.nan,
                        n_observations=len(past),minute_mean5=float(past[-5:].mean()) if len(past) else 0.,minute_mean20=float(past.mean()) if len(past) else 0.,
                        minute_last=float(past[-1]) if len(past) else 0.,start_mean5=float(ss[-5:].mean()) if len(ss) else 0.,start_mean20=float(ss.mean()) if len(ss) else 0.,
                        days_since_play=min(180,(date-lastplay[(club,p)]).days) if (club,p) in lastplay else 180,
                        days_since_club_game=min(180,(date-lastclub[club]).days) if club in lastclub else 180,n_candidates=len(pool[club]),
                        days_since_status=min(180,(date-seen).days) if seen is not None else 180,status_unknown=float(status is None))
                    row.update({f'status_{s}':float(s==status) for s in STATUSES});records.append(row)
                updates.append((r,club,xi,app,complete,status_events.get((int(r.game_id),club),{})))
        # Neither a current XI, minutes nor the current status may enter this day's candidates/features.
        for r,club,xi,app,complete,events in updates:
            observed=set(xi or ())|{p for p,m in app.items() if m>0}|{p for p,s in events.items() if s not in ['not_at_club','not_included']}
            for p in observed:
                if p in member and member[p]!=club:pool[member[p]].discard(p)
                member[p]=club;pool[club].add(p)
            for p in list(pool[club]):
                if complete:usage[(club,p)].append(np.clip(app.get(p,0.)/90,0,1));starts[(club,p)].append(float(p in xi))
                if app.get(p,0.)>0:lastplay[(club,p)]=date
            for p,s in events.items():
                laststatus[(club,p)]=(s,date)
                if s=='not_at_club' and member.get(p)==club:pool[club].discard(p);member.pop(p,None)
            lastclub[club]=date
    return pd.DataFrame(records)


def fit_projection(train,cutoff,availability):
    cutoff=pd.Timestamp(cutoff)
    if len(train) and not (train.date<cutoff).all():raise ValueError('Projection time leakage')
    train=train[train.target.notna()];columns=BASE+STATUS if availability else BASE
    if len(train)<1000 or (cutoff-train.date.min()).days<365:return None,dict(n_train=len(train),train_end=str(train.date.max().date()) if len(train) else None,cutoff=str(cutoff.date()),fallback=True)
    model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=10,learning_rate=.05,random_state=42,early_stopping=False).fit(train[columns],train.target)
    return (model,columns),dict(n_train=len(train),train_end=str(train.date.max().date()),cutoff=str(cutoff.date()),fallback=False)


def projected(model,test):
    return np.clip(test.minute_mean5.to_numpy() if model is None else model[0].predict(test[model[1]]),0,1)


def exposures_from_predictions(frame,prediction,n_fixtures):
    result=[({}, {}) for _ in range(n_fixtures)]
    for (index,side),group in frame.assign(prediction=prediction).groupby(['fixture_index','side'],sort=False):
        weights=np.maximum(group.prediction.to_numpy(),.001);weights/=weights.sum()
        result[int(index)][0 if side=='home' else 1].update({int(p):float(w) for p,w in zip(group.player_id,weights)})
    return result


def prepare():
    fixtures,starters=load_rosters();minutes=load_minutes(fixtures)
    manifest=json.loads((ROOT/'data/availability_manifest.json').read_text())
    if digest(LOCAL/'player_events.csv.gz')!=manifest['processed_events_sha256']:raise ValueError('Changed status events')
    events=pd.read_csv(LOCAL/'player_events.csv.gz');statuses={(int(game),int(club)):dict(zip(g.player_id.astype(int),g.status)) for (game,club),g in events.groupby(['game_id','club_id'])}
    return fixtures,starters,minutes,statuses
