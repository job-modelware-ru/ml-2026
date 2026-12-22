"""Normalize archived source schedules; experiments use the included normalized CSV."""
from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd
from experiment import ROOT

SOURCE_COMMIT='1440627367b26450b1049f5a2b4d670c0400249f'

def normalize_schedule(raw,league,season):
    dates=pd.to_datetime(raw.date,errors='coerce')
    score=raw.score.astype(str).str.extract(r'^\s*(\d+)\s*[–−-]\s*(\d+)\s*$')
    valid=dates.notna()&score.notna().all(axis=1)&raw.home.notna()&raw.away.notna()
    nonleague=valid&(raw['round']!='Bundesliga') if league=='bundesliga' and 'round' in raw else pd.Series(False,index=raw.index)
    valid &= ~nonleague
    frame=pd.DataFrame({'league':league,'season':season,'date':dates[valid].dt.strftime('%Y-%m-%d'),'home':raw.loc[valid,'home'].str.strip(),'away':raw.loc[valid,'away'].str.strip(),'home_goals':score.loc[valid,0].astype(int),'away_goals':score.loc[valid,1].astype(int)})
    if frame.duplicated(['season','home','away']).any():raise ValueError('Duplicate fixture')
    if (frame.home==frame.away).any():raise ValueError('Team plays itself')
    if (frame[['home','away']]=='').any().any():raise ValueError('Empty team')
    return frame,{'raw_rows':len(raw),'completed_rows':len(frame),'excluded_rows':len(raw)-len(frame),'excluded_completed_nonleague':int(nonleague.sum())}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-root',type=Path,default=ROOT.parent/'reference/sports-stats-analysis')
    args=parser.parse_args()
    tables=[]
    manifest=[]
    for league,expected in [('bundesliga',306),('laliga',380)]:
        for year in range(2019,2025):
            source=Path('data/raw/fbref')/f'{league}_{year}-{year+1}'/'schedule_results.csv'
            path=args.source_root/source
            normalized,audit=normalize_schedule(pd.read_csv(path),league,f'{year}-{year+1}')
            if len(normalized)!=expected:raise ValueError(f'{source}: expected {expected}, got {len(normalized)}')
            tables.append(normalized)
            manifest.append({'league':league,'season':f'{year}-{year+1}','source_path':source.as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),**audit})
    output=ROOT/'data/league_matches.csv'
    pd.concat(tables,ignore_index=True).sort_values(['league','date','home']).to_csv(output,index=False)
    report={'source_repository':'https://github.com/StKekc/sports-stats-analysis','source_commit':SOURCE_COMMIT,'import_date':'2026-10-11','files':manifest,'normalized_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'normalized_rows':sum(len(t) for t in tables),'checks':['completed score and parsed dates','expected season counts','duplicate fixtures','teams differ','nonempty teams']}
    (ROOT/'data/league_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
