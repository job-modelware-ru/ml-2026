"""Check whether forecasts and quotes share a verified pre-kickoff information cutoff."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TIMES = ['kickoff','home_lineup_seen_at','away_lineup_seen_at','quote_at','quote_seen_at','forecast_saved_at']
HASHES = ['home_lineup_sha256','away_lineup_sha256','quote_sha256','forecast_sha256']
ODDS = ['odds_A','odds_D','odds_H']
PROBS = ['forecast_A','forecast_D','forecast_H']
REQUIRED = ['fixture_id','league','home','away','market_source','lineup_source','both_xis_confirmed',*TIMES,*HASHES,*ODDS,*PROBS]


def audit(frame):
    missing = sorted(set(REQUIRED)-set(frame.columns))
    if missing:
        raise ValueError('Missing columns: '+', '.join(missing))
    out = frame.copy()
    errors = [[] for _ in range(len(out))]

    def require(ok, code):
        for i in np.flatnonzero(~np.asarray(ok,dtype=bool)):
            errors[i].append(code)

    id_cols = ['fixture_id','league','home','away','market_source','lineup_source']
    require(out[id_cols].fillna('').astype(str).apply(lambda c:c.str.strip().ne('')).all(axis=1),'missing_identity')
    require(out.home!=out.away,'same_team')
    require(~out.duplicated('fixture_id',keep=False),'duplicate_fixture')
    require(out.both_xis_confirmed.astype(str).str.lower()=='true','lineups_unconfirmed')
    for name in HASHES:
        require(out[name].fillna('').astype(str).str.fullmatch(r'[0-9a-fA-F]{64}'),f'invalid_{name}')
    for name in TIMES:
        raw = out[name].fillna('').astype(str)
        explicit = raw.str.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})')
        parsed = pd.to_datetime(raw.where(explicit),utc=True,format='mixed',errors='coerce')
        require(parsed.notna(),f'invalid_{name}')
        out[name] = parsed
    cutoff = out.kickoff-pd.Timedelta(minutes=30)
    lineups = out[['home_lineup_seen_at','away_lineup_seen_at']].max(axis=1)
    require((out.home_lineup_seen_at<=cutoff) & (out.away_lineup_seen_at<=cutoff),'lineup_after_cutoff')
    require(out.quote_at>=lineups,'quote_before_confirmed_lineups')
    require((out.quote_at>=cutoff-pd.Timedelta(minutes=15)) & (out.quote_at<=cutoff),'stale_or_future_quote')
    require((out.quote_seen_at>=out.quote_at) & (out.quote_seen_at<=cutoff),'quote_not_seen_by_cutoff')
    require((out.forecast_saved_at>=lineups) & (out.forecast_saved_at<=cutoff),'forecast_not_saved_in_window')
    odds = out[ODDS].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
    probs = out[PROBS].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
    require(np.isfinite(odds).all(axis=1) & (odds>1).all(axis=1),'invalid_1x2_odds')
    require(np.isfinite(probs).all(axis=1) & (probs>0).all(axis=1) & np.isclose(probs.sum(axis=1),1.),'invalid_forecast')
    out['cutoff'] = cutoff
    out['audit_status'] = ['rejected' if e else 'eligible' for e in errors]
    out['audit_reasons'] = [';'.join(e) for e in errors]
    eligible = out.audit_status=='eligible'
    inverse = 1/odds[eligible]
    out[['market_A','market_D','market_H']] = np.nan
    out.loc[eligible,['market_A','market_D','market_H']] = inverse/inverse.sum(axis=1,keepdims=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.input.resolve()==args.output.resolve():
        parser.error('Output must differ from input')
    frame = pd.read_csv(args.input)
    result = audit(frame)
    result.to_csv(args.output,index=False,lineterminator='\n')
    print(f"Eligible {int((result.audit_status=='eligible').sum())} of {len(result)} fixtures")


if __name__=='__main__':
    main()
