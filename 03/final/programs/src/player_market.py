"""Past-only roster exposure and ridge market innovations conditional on clubs."""
import json
from collections import defaultdict,deque
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from experiment import ROOT
from import_lineups import CACHE,KEYS,digest,reference,align_games
from advanced_experiment import goal_probabilities


def load_rosters(*, include_2025_26=False):
    manifest=json.loads((ROOT/'data/lineup_manifest.json').read_text())
    for name in ['games.csv.gz','game_lineups.csv.gz']:
        if digest(CACHE/name)!=manifest['sources'][name]['sha256']:raise ValueError(f'Changed source: {name}')
    fixtures,_=align_games(pd.read_csv(CACHE/'games.csv.gz'),reference(CACHE))
    if not include_2025_26:
        fixtures=fixtures[fixtures.season<'2025-2026'].copy()
    fixtures.date=pd.to_datetime(fixtures.date)
    ids=set(fixtures.game_id)
    chunks=[c[c.game_id.isin(ids)&c.type.eq('starting_lineup')] for c in pd.read_csv(CACHE/'game_lineups.csv.gz',usecols=['game_id','club_id','player_id','type','date'],chunksize=250000)]
    lineup=pd.concat(chunks,ignore_index=True);dates=fixtures.set_index('game_id')
    if lineup[['game_id','club_id','player_id','date']].isna().any().any():raise ValueError('Missing XI identifiers')
    valid_date=(lineup.date==lineup.game_id.map(dates.date.dt.strftime('%Y-%m-%d')))|(lineup.date==lineup.game_id.map(dates.source_date))
    if not valid_date.all():raise ValueError('XI date mismatch')
    starters={k:tuple(map(int,g.player_id)) for k,g in lineup.groupby(['game_id','club_id'])}
    return fixtures.sort_values(['date','league','home','away']).reset_index(drop=True),starters


def exposure(squad):
    return {int(p):1/11 for p in squad} if squad is not None else {}


def valid_squads(row,starters):
    h=starters.get((row.game_id,row.home_club_id),());a=starters.get((row.game_id,row.away_club_id),())
    valid=len(h)==len(set(h))==11 and len(a)==len(set(a))==11 and not(set(h)&set(a))
    return (h,a) if valid else (None,None)


def roster_exposures(fixtures,starters):
    """Return actual training exposure and past-only inference dictionaries."""
    history=defaultdict(lambda:deque(maxlen=5));last_date={};actual=[];last=[];mean5=[];coverage=[]
    for date,batch in fixtures.groupby('date',sort=True):
        updates=[]
        for r in batch.itertuples():
            h,a=valid_squads(r,starters);sides=[];recent_sides=[];mean_sides=[]
            row={k:getattr(r,k) for k in KEYS}
            for side,club,squad in [('home',r.home_club_id,h),('away',r.away_club_id,a)]:
                past=history[club];sides.append(exposure(squad));recent_sides.append(exposure(past[-1]) if past else {})
                avg=defaultdict(float)
                for previous in past:
                    for p,w in exposure(previous).items():avg[p]+=w/len(past)
                mean_sides.append(dict(avg));row[f'{side}_past_lineups']=len(past)
                row[f'{side}_last_source_date']=str(last_date[club].date()) if club in last_date else ''
                updates.append((club,squad))
            actual.append(tuple(sides));last.append(tuple(recent_sides));mean5.append(tuple(mean_sides));coverage.append(row)
        for club,squad in updates:
            if squad is not None:history[club].append(squad);last_date[club]=date
    return dict(actual=actual,last=last,mean5=mean5),pd.DataFrame(coverage)


def design_row(league,own_club,opponent_club,own,opponents,home,players=True):
    row={f'club_attack:{int(own_club)}':1.,f'club_vulnerability:{int(opponent_club)}':1.,f'intercept:{league}:{int(home)}':1.,
         'missing_own':float(not own),'missing_opponent':float(not opponents)}
    if players:
        row.update({f'player_attack:{p}':w for p,w in own.items()})
        row.update({f'player_vulnerability:{p}':w for p,w in opponents.items()})
    return row


def designs(fixtures,exposures,players=True):
    rows=[]
    for r,(h,a) in zip(fixtures.itertuples(),exposures):
        rows.extend([design_row(r.league,r.home_club_id,r.away_club_id,h,a,True,players),
                     design_row(r.league,r.away_club_id,r.home_club_id,a,h,False,players)])
    return rows


def feature_penalties(names,player_alpha):
    return np.array([player_alpha if n.startswith('player_') else 10. if n.startswith('club_') else .1 for n in names])


def fit(rows,target,dates,cutoff,player_alpha,half_life):
    dates=pd.DatetimeIndex(dates);cutoff=pd.Timestamp(cutoff)
    if len(rows)!=len(target) or len(rows)!=len(dates) or not (dates<cutoff).all():raise ValueError('Training cutoff/shape violated')
    vectorizer=DictVectorizer();x=vectorizer.fit_transform(rows)
    scale=1/np.sqrt(feature_penalties(vectorizer.get_feature_names_out(),player_alpha));x=x.multiply(scale).tocsr()
    weight=2.**(-((cutoff-dates).days.to_numpy())/half_life)
    model=Ridge(alpha=1.,fit_intercept=False,solver='lsqr',tol=1e-9,max_iter=5000).fit(x,target,sample_weight=weight)
    coef=model.coef_*scale
    raw=vectorizer.transform(rows);residual=raw.T@(weight*(raw@coef-target))+coef/(scale**2)
    relative=float(np.max(np.abs(residual))/(1+np.max(np.abs(raw.T@(weight*target)))))
    if not np.isfinite(coef).all() or relative>1e-5:raise RuntimeError(f'Ridge normal equation residual {relative}')
    return (vectorizer,coef),dict(n_rows=len(rows),n_features=x.shape[1],normal_equation_residual=relative,
        train_end=str(dates.max().date()),cutoff=str(cutoff.date()),n_iterations=int(np.max(model.n_iter_)))


def predict(model,rows):
    vectorizer,coef=model
    return np.asarray(vectorizer.transform(rows)@coef).reshape(-1,2)


def correct(baseline,log_rates,innovation,gain):
    if gain==0:return np.array(baseline,copy=True)
    old=goal_probabilities(*np.exp(np.asarray(log_rates)).T)
    new=goal_probabilities(*np.exp(np.asarray(log_rates)+gain*np.clip(innovation,-.7,.7)).T)
    return softmax(np.log(np.maximum(baseline,1e-15))+np.log(np.maximum(new,1e-15))-np.log(np.maximum(old,1e-15)),axis=1)
