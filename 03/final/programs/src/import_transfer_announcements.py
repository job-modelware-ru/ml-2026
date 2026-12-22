"""Audit primary Guardian transfer announcements and historical player capital."""
import json
import re
import unicodedata
import urllib.request
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiment import ROOT
from import_lineups import CACHE,KEYS,digest
from import_market_odds import ALIASES
from import_market_teacher import EXTRA_ALIASES
from historical_valuations import SOURCE_HASH,lookup

LOCAL=CACHE/'guardian_announcements'
URLS={
 'summer2019':'https://interactive.guim.co.uk/docsdata/1N0tDYC5soeRrgpbZkDWkrws_zd-GKVq45ODlZzG-EH4.json',
 'winter2020':'https://interactive.guim.co.uk/docsdata-test/1jhha-Gzxgh8fN2J1ZU8pRUMQZv6L0NKKaaJDLPtHqGo.json',
 'summer2020':'https://interactive.guim.co.uk/docsdata-test/1Qpc2Szu2fhjn5HbwpcsE70UdM_UgvlNmd4R4oLAdQfk.json',
 'winter2021':'https://interactive.guim.co.uk/docsdata/1V_SpJ8gg6OR_Jj_M-0Wz5AL93MdtMCcHMc1d5-aVbME.json',
 'summer2021':'https://interactive.guim.co.uk/docsdata/1stnMrwQdpXwNubJelzAZDmzw9QqJhHJJ1mrjs3Bt9hQ.json',
 'winter2022':'https://interactive.guim.co.uk/2021/09/tw-men-winter-2022/transfersData.json',
 'summer2022':'https://interactive.guim.co.uk/2022/tw-men-summer-2022/transfersData.json',
 'winter2023':'https://interactive.guim.co.uk/2023/tw-men-winter-2023/transfersData.json',
 'summer2023':'https://interactive.guim.co.uk/2023/tw-men-summer-2023/transfersData.json',
 'winter2024':'https://interactive.guim.co.uk/2024/tw-men-winter-2024/transfersData.json',
 'summer2024':'https://interactive.guim.co.uk/2024/07/transfers/men-summer-2024.json',
 'winter2025':'https://interactive.guim.co.uk/2024/07/transfers/men-winter-2025.json'}
# Twelve windows: summer 2019 through winter 2025 inclusive.


def normalize(value):
    value=''.join(c for c in unicodedata.normalize('NFKD',str(value)).casefold() if not unicodedata.combining(c))
    return re.sub('[^a-z0-9]','',value)


def clubs():
    data=pd.read_csv(ROOT/'data/division_market_matches.csv');mapping=defaultdict(set)
    for league,g in data.groupby('league'):
        for name in set(g.home)|set(g.away):mapping[normalize(name)].add((league,name))
        for raw,name in {**ALIASES[league],**EXTRA_ALIASES[league]}.items():mapping[normalize(raw)].add((league,name))
    extra={'Manchester United':('epl','Manchester Utd'),'Tottenham Hotspur':('epl','Tottenham'),'Newcastle United':('epl','Newcastle Utd'),
        'West Ham United':('epl','West Ham'),'Wolverhampton Wanderers':('epl','Wolves'),'Leicester City':('epl','Leicester City'),
        'Leeds United':('epl','Leeds United'),'Nottingham Forest':('epl',"Nott'ham Forest"),'Bayer Leverkusen':('bundesliga','Leverkusen'),
        'Borussia Dortmund':('bundesliga','Dortmund'),'Borussia Mönchengladbach':('bundesliga','Gladbach'),'Eintracht Frankfurt':('bundesliga','Eint Frankfurt'),
        'Athletic Bilbao':('laliga','Athletic Club'),'Real Valladolid':('laliga','Valladolid'),'Real Betis':('laliga','Betis'),'Real Oviedo':('laliga','Oviedo'),
        'Arminia Bielefeld':('bundesliga','Arminia'),'Hertha Berlin':('bundesliga','Hertha BSC'),'Darmstadt':('bundesliga','Darmstadt 98'),'Cologne':('bundesliga','Köln'),'Sheffield United':('epl','Sheffield Utd')}
    for raw,item in extra.items():
        if item not in {(l,n) for l,g in data.groupby('league') for n in set(g.home)|set(g.away)}:raise ValueError(f'Alias not in frozen calendar: {item}')
        mapping[normalize(raw)].add(item)
    return {name:next(iter(values)) for name,values in mapping.items() if len(values)==1}


def extract(doc,window):
    sheets=doc.get('sheets',{});entries=next((v for k,v in sheets.items() if k.lower()=='transfers'),[])
    if not entries:raise ValueError(f'No transfers: {window}')
    rows=[]
    for i,entry in enumerate(entries):
        fields={normalize(k):v for k,v in entry.items()}
        def get(*keys):return next((fields[normalize(k)] for k in keys if normalize(k) in fields),'')
        rows.append(dict(window=window,source_row=i+1,player=str(get('Player name')),previous_club=str(get('What was the previous club?','Previous club')),
            new_club=str(get('What is the new club?','New club')),transfer_type=str(get('Transfer type')),status=str(get('Transfer status')),
            announced_raw=str(get('On what date was the transfer announced?','On what date was the transfer signed?','Date')),
            timestamp_raw=str(get('Timestamp'))))
    return rows


def dates(row):
    year=int(row.window[-4:]);date=pd.to_datetime(row.announced_raw,dayfirst=not bool(re.match(r'^\d{4}[-/]',row.announced_raw)),errors='coerce')
    timestamp=pd.NaT
    if re.fullmatch(r'\d{12,14}',row.timestamp_raw):timestamp=pd.to_datetime(int(row.timestamp_raw),unit='ms',errors='coerce')
    else:timestamp=pd.to_datetime(row.timestamp_raw,dayfirst=not bool(re.match(r'^\d{4}[-/]',row.timestamp_raw)),errors='coerce',utc=True)
    if pd.notna(timestamp) and getattr(timestamp,'tzinfo',None) is not None:timestamp=timestamp.tz_convert(None)
    if pd.notna(date) and getattr(date,'tzinfo',None) is not None:date=date.tz_convert(None)
    # The dataset's timestamp is not assumed to be a verified first-publication time.
    for value in [date,timestamp]:
        if pd.notna(value) and not year-1<=value.year<=year+1:return pd.NaT,pd.NaT
    return date,timestamp


def main():
    LOCAL.mkdir(parents=True,exist_ok=True);mapping=clubs()
    def fetch(item):
        window,url=item;path=LOCAL/f'{window}.json'
        if not path.exists():
            for attempt in range(3):
                try:
                    content=urllib.request.urlopen(url,timeout=45).read();path.write_bytes(content);break
                except urllib.error.HTTPError:raise
                except (urllib.error.URLError,TimeoutError,ConnectionError):
                    if attempt==2:raise
                    time.sleep(attempt+1)
        doc=json.loads(path.read_bytes());rows=extract(doc,window)
        unmapped=[]
        for league in ['Premier League','La Liga','Bundesliga']:
            for record in doc['sheets'].get(league,[]):
                name=record.get('team_name',record.get('Team name',''))
                if name and normalize(name) not in mapping:unmapped.append([league,name])
        if unmapped:raise ValueError(f'Unmapped source top-league registry: {unmapped}')
        return rows,dict(window=window,url=url,sha256=digest(path),bytes=path.stat().st_size,n_rows=len(rows),registry_unmapped=unmapped,columns=list(next(v for k,v in doc['sheets'].items() if k.lower()=='transfers')[0]))
    sources=[];rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for r,s in pool.map(fetch,URLS.items()):rows.extend(r);sources.append(s);print('transfer source',s['window'],s['n_rows'],flush=True)
    raw=pd.DataFrame(rows);mapping=clubs();name_ids=defaultdict(set)
    manifest=json.loads((ROOT/'data/lineup_manifest.json').read_text())
    if digest(CACHE/'appearances.csv.gz')!=manifest['sources']['appearances.csv.gz']['sha256']:raise ValueError('Appearance snapshot changed')
    for chunk in pd.read_csv(CACHE/'appearances.csv.gz',usecols=['player_id','player_name'],chunksize=250000):
        for p,name in chunk.drop_duplicates().itertuples(index=False):
            if pd.notna(name):name_ids[normalize(name)].add(int(p))
    names={name:next(iter(ids)) for name,ids in name_ids.items() if len(ids)==1}
    value_path=CACHE/'player_valuations.csv.gz'
    if digest(value_path)!=SOURCE_HASH:raise ValueError('Valuation snapshot changed')
    values=pd.read_csv(value_path,usecols=['player_id','date','market_value_in_eur'],parse_dates=['date'])
    histories={int(p):(g.date.to_numpy(),g.market_value_in_eur.to_numpy()) for p,g in values.sort_values('date').groupby('player_id')}
    audit=[];events=[];seen=set()
    for r in raw.itertuples():
        date,stamp=dates(r);kind=r.transfer_type.strip().lower();status=r.status.strip().lower();reason='accepted'
        if pd.isna(date):reason='missing_or_invalid_announcement_date'
        elif any(k in kind for k in ['joining','extended']):reason='future_or_extended_transfer'
        elif status not in ['done deal','done','confirmed']:reason='not_done_deal'
        elif normalize(r.player) in ['', 'nan', 'none'] or normalize(r.previous_club)==normalize(r.new_club):reason='missing_identity_or_self_transfer'
        key=(normalize(r.player),normalize(r.previous_club),normalize(r.new_club),str(date),kind)
        if key in seen:reason='duplicate'
        seen.add(key)
        old=mapping.get(normalize(r.previous_club));new=mapping.get(normalize(r.new_club))
        if reason=='accepted' and old is None and new is None:reason='outside_frozen_clubs'
        p=names.get(normalize(r.player));valuation=lookup(histories,p,date-pd.Timedelta(days=30)) if p is not None and pd.notna(date) else None
        entry=dict(window=r.window,source_row=r.source_row,player_name=r.player,previous_club=r.previous_club,new_club=r.new_club,
            transfer_type=r.transfer_type,status=r.status,announced=str(date.date()) if pd.notna(date) else '',timestamp=str(stamp) if pd.notna(stamp) else '',
            reason=reason,player_mapped=p is not None,value_known=valuation is not None,value_eur=valuation[0] if valuation else np.nan,
            value_date=str(valuation[1].date()) if valuation else '',previous_club_mapped=old is not None,new_club_mapped=new is not None)
        audit.append(entry)
        if reason!='accepted':continue
        year=int(r.window[-4:]);activation=pd.Timestamp(year,8,15) if r.window=='summer2020' else pd.Timestamp(year,7,15) if r.window.startswith('summer') else pd.Timestamp(year,1,8)
        latest=max(date,stamp.normalize()) if pd.notna(stamp) else date
        for lag in [7,30]:
            available=max(latest+pd.Timedelta(days=lag),activation)
            for direction,club in [('outgoing',old),('incoming',new)]:
                if club is not None:events.append(dict(window=r.window,source_row=r.source_row,league=club[0],club=club[1],direction=direction,lag=lag,
                    available_at=available,announced=date,value_eur=valuation[0] if valuation else 0.,value_known=valuation is not None,
                    value_date=valuation[1] if valuation else pd.NaT,player_mapped=p is not None))
    audit=pd.DataFrame(audit);events=pd.DataFrame(events).sort_values(['available_at','league','club','direction','window','source_row'])
    audit.to_csv(ROOT/'data/transfer_announcement_audit.csv',index=False);events.to_csv(ROOT/'data/transfer_capital_events.csv',index=False)
    manifest=dict(n_sources=len(sources),n_raw=len(raw),n_accepted=int(audit.reason.eq('accepted').sum()),n_club_events=len(events),reasons=audit.reason.value_counts().to_dict(),
        n_accepted_mapped_players=int(audit.loc[audit.reason.eq('accepted'),'player_mapped'].sum()),n_accepted_known_values=int(audit.loc[audit.reason.eq('accepted'),'value_known'].sum()),
        sources=sources,source_registry_unmapped=[item for source in sources for item in source['registry_unmapped']],valuation_source_sha256=SOURCE_HASH,publication_timestamp_verified=False,fees_used=False,current_club_used=False,
        alias_mapping=sorted([dict(alias=k,league=v[0],club=v[1]) for k,v in mapping.items()],key=lambda x:x['alias']),
        import_code_sha256=digest(ROOT/'src/import_transfer_announcements.py'),appearance_source_sha256=digest(CACHE/'appearances.csv.gz'),club_calendar_sha256=digest(ROOT/'data/division_market_matches.csv'))
    (ROOT/'data/transfer_capital_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print({k:v for k,v in manifest.items() if k not in ['sources','alias_mapping']},flush=True)


if __name__=='__main__':main()
