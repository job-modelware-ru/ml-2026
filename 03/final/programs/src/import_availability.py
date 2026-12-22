"""Freeze and audit public historical status panels against the existing calendar."""
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from experiment import ROOT
from import_lineups import CACHE,KEYS,digest
from player_market import load_rosters,valid_squads

SNAPSHOT='5c6286c24dd58b3c9a6b4f5ccbd0c6e6466cb7dd'
REPOSITORY='https://github.com/withqwerty/availability-data'
CODES={'epl':'GB1','laliga':'ES1','bundesliga':'L1'}
LOCAL=CACHE/'availability';LOCAL.mkdir(parents=True,exist_ok=True)
STATUSES=['starting','sub_in','bench','injured','suspended','national_team','not_in_squad','not_at_club','not_included','other_absence','absent']


def main():
    tree=json.load(urllib.request.urlopen(f'https://api.github.com/repos/withqwerty/availability-data/git/trees/{SNAPSHOT}?recursive=1'))
    paths=[r['path'] for r in tree['tree'] if re.match(r'raw/(GB1|ES1|L1)/202[0-4]/.*\.json$|raw/(GB1|ES1|L1)/2019/.*\.json$',r['path'])]
    def fetch(path):
        url=f'https://raw.githubusercontent.com/withqwerty/availability-data/{SNAPSHOT}/{path}';target=LOCAL/path;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            for attempt in range(3):
                try:
                    content=urllib.request.urlopen(url,timeout=45).read();target.write_bytes(content);break
                except urllib.error.HTTPError:
                    raise
                except (urllib.error.URLError,TimeoutError,ConnectionError):
                    if attempt==2:raise
                    time.sleep(attempt+1)
        return dict(path=path,url=url,sha256=digest(target),bytes=target.stat().st_size),json.loads(target.read_bytes())
    sources=[];documents={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(source,doc) in enumerate(pool.map(fetch,paths)):
            sources.append(source);key=(int(doc['tmId']),int(doc['season']))
            if key in documents:raise ValueError('Duplicated club-season source')
            documents[key]=doc
            if i%30==0:print('download status panels',i+1,len(paths),flush=True)
    fixtures,starters=load_rosters();games=pd.read_csv(CACHE/'games.csv.gz',usecols=['game_id','round']);fixtures=fixtures.merge(games,on='game_id',validate='one_to_one')
    rows=[];audit=[]
    for r in fixtures.itertuples():
        match=re.fullmatch(r'(\d+)\. Matchday',str(r.round))
        if not match:raise ValueError(f'Unknown round {r.round}')
        round_=match.group(1);year=int(r.season[:4]);h,a=valid_squads(r,starters)
        for side,club,xi in [('home',int(r.home_club_id),h),('away',int(r.away_club_id),a)]:
            doc=documents.get((club,year));events={}
            if doc:
                for competition in doc['competitions']:
                    if competition['code']!=CODES[r.league]:continue
                    for player in competition['players']:
                        for event in player['matches']:
                            if str(event['round'])==round_:
                                p=int(player['tmId'])
                                if p in events:raise ValueError('Duplicate player status in a round')
                                events[p]=event['status']
            actual=set(xi or ());observed={p for p,s in events.items() if s=='starting'}
            valid=bool(len(actual)==11 and actual==observed)
            reason='ok' if valid else 'missing_panel' if doc is None else 'starting_XI_mismatch'
            audit.append({**{k:getattr(r,k) for k in KEYS},'club_id':club,'side':side,'valid':valid,'reason':reason,
                'n_statuses':len(events),'n_starting':len(observed),'n_expected_starting':len(actual),'round':int(round_)})
            if valid:
                for p,status in events.items():
                    if status not in STATUSES:raise ValueError(f'Unknown status {status}')
                    rows.append(dict(game_id=r.game_id,club_id=club,player_id=p,date=str(r.date.date()),status=status))
    events=pd.DataFrame(rows);events.to_csv(LOCAL/'player_events.csv.gz',index=False)
    pd.DataFrame(audit).to_csv(ROOT/'data/availability_audit.csv',index=False)
    manifest=dict(repository=REPOSITORY,snapshot=SNAPSHOT,n_sources=len(sources),n_player_events=len(events),n_valid_sides=int(pd.DataFrame(audit).valid.sum()),
        n_fixture_sides=len(audit),n_invalid_sides=int((~pd.DataFrame(audit).valid).sum()),status_counts=events.status.value_counts().to_dict(),
        status_details_used=False,historical_publication_time_verified=False,processed_events_sha256=digest(LOCAL/'player_events.csv.gz'),
        import_code_sha256=digest(ROOT/'src/import_availability.py'),sources=sources)
    (ROOT/'data/availability_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print({k:v for k,v in manifest.items() if k!='sources'},flush=True)


if __name__=='__main__':main()
