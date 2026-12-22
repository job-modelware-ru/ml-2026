"""Audit starting lineups and export point-in-time match features, without player IDs."""
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import ROOT, make_features
from import_market_odds import ALIASES

CACHE = ROOT/'artifacts/lineup_source'
COMPETITIONS = {'GB1': 'epl', 'ES1': 'laliga', 'L1': 'bundesliga'}
KEYS = ['league', 'season', 'date', 'home', 'away']
SCORES = ['home_goals', 'away_goals']
NAMES = ['continuity', 'selection', 'production', 'residual', 'experience']
SOURCE = 'https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/'
EPL_SOURCE = 'https://www.football-data.co.uk/mmz4281/2526/E0.csv'
DATE_CORRECTIONS = [
    {'home':'Atlético Madrid','away':'Elche','from':'2022-12-30','to':'2022-12-29',
     'source':'https://www.laliga.com/laliga-easports/resultados/2022-23/jornada-15'},
    {'home':'Granada','away':'Athletic Club','from':'2023-12-10','to':'2023-12-11',
     'source':'https://www.laliga.com/partido/temporada-2023-2024-laliga-easports-granada-cf-athletic-club-16'},
]


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def reference(cache):
    historical = pd.read_csv(ROOT/'data/enriched_matches.csv')[KEYS+SCORES]
    confirmed = pd.read_csv(ROOT/'data/confirmatory_matches.csv')[KEYS+SCORES]
    epl = pd.read_csv(cache/'epl_2526.csv', encoding='latin-1', usecols=['Date','HomeTeam','AwayTeam','FTHG','FTAG'])
    epl.columns = ['date', 'home', 'away', *SCORES]
    epl['date'] = pd.to_datetime(epl.date, format='%d/%m/%Y').dt.strftime('%Y-%m-%d')
    for field in ['home','away']:
        epl[field] = epl[field].replace(ALIASES['epl'])
    base = pd.concat([historical, confirmed, epl.assign(league='epl', season='2025-2026')], ignore_index=True)
    if len(base) != 7462 or base.duplicated(KEYS).any() or base[KEYS+SCORES].isna().any().any():
        raise ValueError('Reference calendar is incomplete or duplicated')
    return base


def align_games(raw, base):
    games = raw[raw.competition_id.isin(COMPETITIONS) & raw.season.between(2019, 2025)].copy()
    games['league'] = games.competition_id.map(COMPETITIONS)
    games['season'] = games.season.astype(str) + '-' + (games.season+1).astype(str)
    games = games.rename(columns={'home_club_goals':'home_goals','away_club_goals':'away_goals'})
    score_keys = ['league','season','date', *SCORES]
    seeds = games.drop_duplicates(score_keys, keep=False).merge(base.drop_duplicates(score_keys, keep=False), on=score_keys, validate='one_to_one')
    votes = pd.concat([seeds[['league', side+'_club_id', side]].set_axis(['league','club_id','name'],axis=1) for side in ['home','away']])
    counts = votes.value_counts().rename('votes').reset_index().sort_values('votes', ascending=False)
    winners = counts.drop_duplicates(['league','club_id']).copy()
    totals = votes.groupby(['league','club_id']).size()
    winners['total'] = [totals.loc[l,c] for l,c in zip(winners.league,winners.club_id)]
    if (winners.votes < 3).any() or (winners.votes*2 <= winners.total).any() or winners.duplicated(['league','name']).any():
        raise ValueError('Club identity is ambiguous')
    mapping = winners.set_index(['league','club_id']).name
    for side in ['home','away']:
        games[side] = [mapping.get((l,c)) for l,c in zip(games.league,games[side+'_club_id'])]
    if games[['home','away']].isna().any().any():
        raise ValueError('Unmapped source club')
    games['source_date'] = games.date
    for correction in DATE_CORRECTIONS:
        mask = (games.league=='laliga') & (games.home==correction['home']) & (games.away==correction['away']) & (games.date==correction['from'])
        games.loc[mask,'date'] = correction['to']
    source_keys = ['game_id','home_club_id','away_club_id','source_date',*KEYS,*SCORES]
    joined = base.merge(games[source_keys], on=KEYS, validate='one_to_one', how='outer', indicator=True, suffixes=('','_source'))
    bad = (joined._merge != 'both') | (joined.home_goals != joined.home_goals_source) | (joined.away_goals != joined.away_goals_source)
    if bad.any():
        raise ValueError(f'{int(bad.sum())} fixture or score differences:\n{joined.loc[bad,KEYS+SCORES+["home_goals_source","away_goals_source","_merge"]].head(20).to_string(index=False)}')
    return joined.drop(columns=['_merge','home_goals_source','away_goals_source']), winners


def load_players(cache, fixtures):
    ids = set(fixtures.game_id)
    lineup = pd.concat([c[c.game_id.isin(ids) & (c.type=='starting_lineup')]
                        for c in pd.read_csv(cache/'game_lineups.csv.gz', usecols=['game_id','club_id','player_id','type','date'], chunksize=250000)])
    if lineup[['game_id','club_id','player_id','date']].isna().any().any():
        raise ValueError('Missing identifiers in starting lineups')
    matches = fixtures.set_index('game_id')
    if not ((lineup.date == lineup.game_id.map(matches.date)) | (lineup.date == lineup.game_id.map(matches.source_date))).all():
        raise ValueError('Lineup dates do not agree with fixtures')
    starters = {key: list(g.player_id) for key,g in lineup.groupby(['game_id','club_id'])}
    appearances = pd.concat([c[c.game_id.isin(ids)] for c in pd.read_csv(cache/'appearances.csv.gz',
                            usecols=['game_id','player_id','player_club_id','date','minutes_played','goals','assists'], chunksize=250000)])
    dates_ok = (appearances.date == appearances.game_id.map(matches.date)) | (appearances.date == appearances.game_id.map(matches.source_date))
    if appearances.duplicated(['game_id','player_id']).any() or not dates_ok.all():
        raise ValueError('Appearance identity or date mismatch')
    app = {}
    for game, group in appearances.groupby('game_id'):
        clubs = {matches.loc[game,'home_club_id'], matches.loc[game,'away_club_id']}
        if not set(group.player_club_id) <= clubs:
            raise ValueError('Appearance for unexpected club')
        valid = group[['minutes_played','goals','assists']].notna().all(axis=1) & group.minutes_played.between(0, 130) & (group.goals >= 0) & (group.assists >= 0)
        app[game] = [(r.player_id, r.minutes_played, r.goals+r.assists) for r in group[valid].itertuples()]
    return starters, app


def build_features(fixtures, starters, appearances):
    minutes, production, residual, starts = (defaultdict(float) for _ in range(4))
    recent = defaultdict(lambda: deque(maxlen=5))
    base = pd.concat([make_features(part.reset_index(drop=True)) for _,part in fixtures.groupby('league')], ignore_index=True)
    results = []
    for _, day in base.groupby('date', sort=True):
        updates = []
        for r in day.itertuples():
            home = starters.get((r.game_id,r.home_club_id), [])
            away = starters.get((r.game_id,r.away_club_id), [])
            h_ok, a_ok = len(home)==len(set(home))==11, len(away)==len(set(away))==11
            if set(home) & set(away):
                h_ok = a_ok = False
            features = {'game_id':r.game_id,'lineup_complete':h_ok and a_ok}
            if h_ok and a_ok:
                parts = []
                for club, ids in [(r.home_club_id,home),(r.away_club_id,away)]:
                    history = recent[club]
                    previous = history[-1] if history else None
                    observed = [s for s in history if s is not None]
                    parts.append(np.array([
                        len(set(ids)&previous)/11 if previous is not None else .5,
                        sum(len(set(ids)&s) for s in observed)/(11*len(observed)) if observed else .5,
                        np.mean([(90*production[p]+.2*450)/(minutes[p]+450) for p in ids]),
                        np.mean([residual[p]/(starts[p]+10) for p in ids]),
                        np.mean([minutes[p]>=450 for p in ids]),
                    ]))
                for j, name in enumerate(NAMES):
                    features[name+'_diff'] = parts[0][j]-parts[1][j]
                    features[name+'_mean'] = (parts[0][j]+parts[1][j])/2
            results.append(features)
            expected = 1/(1+10**(-(r.elo_diff+80)/400))
            score = {'H':1.,'D':.5,'A':0.}[r.target]
            updates.append((r.game_id,r.home_club_id,r.away_club_id,home if h_ok else None,away if a_ok else None,score-expected))
        for game,h,a,home,away,delta in updates:
            for club,ids,change in [(h,home,delta),(a,away,-delta)]:
                recent[club].append(None if ids is None else set(ids))
                for p in ids or []:
                    residual[p] += change
                    starts[p] += 1
            for p,mins,contributions in appearances.get(game,[]):
                minutes[p] += mins
                production[p] += contributions
    return base.merge(pd.DataFrame(results), on='game_id', validate='one_to_one')


def main():
    base = reference(CACHE)
    fixtures, clubs = align_games(pd.read_csv(CACHE/'games.csv.gz'), base)
    fixtures.date = pd.to_datetime(fixtures.date)
    fixtures['target'] = np.where(fixtures.home_goals>fixtures.away_goals,'H',np.where(fixtures.home_goals==fixtures.away_goals,'D','A'))
    # Audit source dates as calendar strings before building datetime-based histories.
    starters, appearances = load_players(CACHE, fixtures.assign(date=fixtures.date.dt.strftime('%Y-%m-%d')))
    frame = build_features(fixtures, starters, appearances).sort_values(KEYS)
    from experiment import FEATURES
    columns = KEYS+SCORES+['target','lineup_complete']+FEATURES+[n+'_'+s for n in NAMES for s in ['diff','mean']]
    output = ROOT/'data/lineup_features.csv'
    frame[columns].to_csv(output, index=False, lineterminator='\n')
    cover = frame.groupby(['league','season']).lineup_complete.agg(fixtures='size',complete='sum').reset_index()
    source = {name:{'url':EPL_SOURCE if name=='epl_2526.csv' else SOURCE+name, 'sha256':digest(CACHE/name)}
              for name in ['games.csv.gz','game_lineups.csv.gz','appearances.csv.gz','epl_2526.csv']}
    manifest = {'retrieved':'2026-11-08','sources':source,'club_mapping':clubs.to_dict('records'),
                'fixture_score_mismatches':0,'date_corrections':DATE_CORRECTIONS,'coverage':cover.to_dict('records'),
                'raw_archives_committed':False,'publication_timestamps_available':False,
                'observed_player_ids':len({p for roster in starters.values() for p in roster}),
                'baseline_references':{name:digest(ROOT/'data'/name) for name in ['enriched_matches.csv','confirmatory_matches.csv']},
                'sha256':digest(output)}
    (ROOT/'data/lineup_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(cover.to_string(index=False))


if __name__ == '__main__':
    main()
