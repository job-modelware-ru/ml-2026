"""Audit nine older public price files against the existing match calendar."""
import hashlib
import json
import numpy as np
import pandas as pd
from experiment import ROOT, CLASSES
from import_lineups import CACHE, KEYS
from import_market_odds import download, parse_csv, SOURCE_ROOT, LEAGUES, ALIASES
from market_residual import MARKET

EXTRA_ALIASES = {'epl': {'Norwich': 'Norwich City'},
                 'bundesliga': {'Paderborn': 'Paderborn 07', 'Fortuna Dusseldorf': 'Düsseldorf',
                                'Bielefeld': 'Arminia', 'Greuther Furth': 'Greuther Fürth'}, 'laliga': {}}


def main():
    reference = pd.read_csv(ROOT/'data/enriched_matches.csv', parse_dates=['date'])
    records = []; sources = []; audits = []
    for league, info in LEAGUES.items():
        for season, code in [('2019-2020', '1920'), ('2020-2021', '2021'), ('2021-2022', '2122')]:
            url = f"{SOURCE_ROOT}/{code}/{info['code']}.csv"
            path = CACHE/f'market_teacher_{code}_{info["code"]}.csv'
            content = path.read_bytes() if path.exists() else download(url)
            path.write_bytes(content)
            raw = parse_csv(content)
            source = pd.DataFrame(dict(league=league, season=season,
                date=pd.to_datetime(raw.Date, dayfirst=True),
                home=raw.HomeTeam.replace({**ALIASES[league], **EXTRA_ALIASES[league]}),
                away=raw.AwayTeam.replace({**ALIASES[league], **EXTRA_ALIASES[league]}),
                source_home_goals=raw.FTHG, source_away_goals=raw.FTAG))
            odds = raw[[f'B365{c}' for c in CLASSES]].apply(pd.to_numeric, errors='coerce').to_numpy()
            valid = np.isfinite(odds).all(axis=1) & (odds>1).all(axis=1)
            q = 1/odds; q /= q.sum(axis=1, keepdims=True); q[~valid] = np.nan
            source[MARKET] = q
            expected = reference[(reference.league==league) & (reference.season==season)]
            joined = expected.merge(source, on=KEYS, how='outer', validate='one_to_one', indicator=True)
            missing = joined[joined._merge!='both']
            if len(missing):
                raise ValueError(f'Unmatched {league} {season}:\n{missing[KEYS].to_string(index=False)}')
            if not ((joined.home_goals==joined.source_home_goals) & (joined.away_goals==joined.source_away_goals)).all():
                raise ValueError(f'Score mismatch {league} {season}')
            records.append(joined[KEYS+MARKET])
            audits.append(dict(league=league, season=season, n=len(joined), invalid_prices=int((~valid).sum()),
                               unmatched=0, score_mismatches=0, date_mismatches=0))
            sources.append(dict(url=url, sha256=hashlib.sha256(content).hexdigest(), n_bytes=len(content)))
            print(league, season, len(joined), 'matched', flush=True)
    frozen = pd.read_csv(ROOT/'results/market_backtest/market_matches.csv', parse_dates=['date'])
    combined = pd.concat([*records, frozen[KEYS+MARKET]], ignore_index=True).sort_values(KEYS)
    assert len(combined)==6396 and not combined.duplicated(KEYS).any()
    combined.to_csv(ROOT/'data/market_teacher_history.csv', index=False)
    (ROOT/'data/market_teacher_manifest.json').write_text(json.dumps(dict(source='https://www.football-data.co.uk/data.php',
        downloaded_on='2026-11-29', purpose='private university research, historical match prediction',
        sources=sources, audits=audits, n_total=len(combined), n_valid=int(combined[MARKET].notna().all(axis=1).sum()),
        later_prices='unchanged frozen market_backtest rows'), indent=2)+'\n')


if __name__=='__main__':
    main()
