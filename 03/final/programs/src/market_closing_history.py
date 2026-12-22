"""Extract past closing observations from already audited local price archives."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import ROOT, CLASSES
from import_lineups import CACHE, KEYS, digest
from import_market_odds import ALIASES, LEAGUES, parse_csv
from import_market_teacher import EXTRA_ALIASES
from market_residual import MARKET

CLOSING = [f'past_close_p_{c}' for c in CLASSES]


def main():
    manifest = json.loads((ROOT/'data/market_teacher_manifest.json').read_text())
    old = pd.read_csv(ROOT/'data/market_teacher_history.csv', parse_dates=['date'])
    scores = pd.read_csv(ROOT/'data/enriched_matches.csv', parse_dates=['date'])
    records = []; audits = []
    for source in manifest['sources']:
        code, name = source['url'].split('/')[-2:]
        path = CACHE/f'market_teacher_{code}_{name}'
        if digest(path)!=source['sha256']:
            raise ValueError(f'Changed source archive: {path}')
        league = next(k for k, v in LEAGUES.items() if v['code']+'.csv'==name)
        season = next(s for s, c in [('2019-2020','1920'), ('2020-2021','2021'), ('2021-2022','2122')] if c==code)
        raw = parse_csv(path.read_bytes()); aliases = {**ALIASES[league], **EXTRA_ALIASES[league]}
        frame = pd.DataFrame(dict(league=league, season=season, date=pd.to_datetime(raw.Date, dayfirst=True),
            home=raw.HomeTeam.replace(aliases), away=raw.AwayTeam.replace(aliases),
            source_home_goals=raw.FTHG, source_away_goals=raw.FTAG))
        odds = raw[[f'B365C{c}' for c in CLASSES]].apply(pd.to_numeric, errors='coerce').to_numpy()
        valid = np.isfinite(odds).all(axis=1) & (odds>1).all(axis=1)
        q = np.full_like(odds, np.nan); q[valid] = 1/odds[valid]; q[valid] /= q[valid].sum(axis=1, keepdims=True)
        frame[CLOSING] = q
        checked = scores[(scores.league==league) & (scores.season==season)].merge(frame, on=KEYS, how='outer', validate='one_to_one', indicator=True)
        if not ((checked._merge=='both') & (checked.home_goals==checked.source_home_goals) & (checked.away_goals==checked.source_away_goals)).all():
            raise ValueError('Closing source calendar/score mismatch')
        records.append(frame[KEYS+CLOSING])
        audits.append(dict(league=league, season=season, n=len(frame), missing_closing=int((~valid).sum()), sha256=source['sha256']))
    later = pd.read_csv(ROOT/'data/market_odds.csv', parse_dates=['date'])
    odds = later[[f'closing_odds_{c}' for c in CLASSES]].to_numpy()
    q = 1/odds; q /= q.sum(axis=1, keepdims=True)
    part = later[KEYS].copy(); part[CLOSING] = q; records.append(part)
    combined = old.merge(pd.concat(records, ignore_index=True), on=KEYS, how='left', validate='one_to_one')
    combined['closing_fallback_to_early'] = combined[CLOSING].isna().any(axis=1)
    mask = combined.closing_fallback_to_early
    combined.loc[mask, CLOSING] = combined.loc[mask, MARKET].to_numpy()
    assert len(combined)==6396 and not combined.duplicated(KEYS).any()
    assert np.isfinite(combined[CLOSING]).all().all()
    combined.to_csv(ROOT/'data/market_state_history.csv', index=False)
    (ROOT/'data/market_state_manifest.json').write_text(json.dumps(dict(n_rows=len(combined), n_fallback=int(mask.sum()),
        early_source_sha256=digest(ROOT/'data/market_teacher_history.csv'), later_source_sha256=digest(ROOT/'data/market_odds.csv'),
        local_sources=audits, new_downloads=0, current_fixture_closing_used_for_forecast=False), indent=2)+'\n')
    print('closing history:', len(combined), 'fallback:', int(mask.sum()))


if __name__=='__main__':
    main()
