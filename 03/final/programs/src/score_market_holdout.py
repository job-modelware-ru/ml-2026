"""Score a frozen, time-aligned evaluation cohort once its results are available."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from market_residual import interval

CLASSES = ['A','D','H']
MODELS = ['baseline','candidate','market']


def score(plan, forecasts, results):
    for frame in [plan,forecasts,results]:
        if frame.fixture_id.isna().any() or frame.fixture_id.duplicated().any():
            raise ValueError('Fixture IDs must be present and unique')
    if set(forecasts.fixture_id)-set(plan.fixture_id) or set(results.fixture_id)-set(plan.fixture_id):
        raise ValueError('Unexpected fixture outside the frozen cohort')
    data = plan.merge(forecasts,on='fixture_id',how='left',validate='one_to_one')
    data = data.merge(results[['fixture_id','target']],on='fixture_id',how='left',validate='one_to_one')
    def utc(column):
        raw = data[column].astype('string')
        explicit = raw.str.contains(r'(?:Z|[+-]\d{2}:\d{2})$',regex=True,na=False)
        return pd.to_datetime(raw.where(explicit),utc=True,format='mixed',errors='coerce')
    kickoff = utc('kickoff')
    if kickoff.isna().any():
        raise ValueError('Invalid kickoff in the frozen cohort')
    cutoff = kickoff-pd.Timedelta(hours=24)
    quote = utc('quote_at')
    times = (utc('baseline_saved_at').le(cutoff) & utc('candidate_saved_at').le(cutoff)
             & quote.between(cutoff-pd.Timedelta(minutes=30),cutoff)
             & utc('quote_seen_at').between(quote,cutoff))
    valid = {}
    for model in MODELS:
        p = data[[f'{model}_{label}' for label in CLASSES]].apply(pd.to_numeric,errors='coerce').to_numpy()
        valid[model] = np.isfinite(p).all(axis=1)&(p>0).all(axis=1)&np.isclose(p.sum(axis=1),1)
    data['valid_time'] = times
    data['valid_probabilities'] = np.logical_and.reduce(list(valid.values()))
    data['valid_result'] = data.target.isin(CLASSES)
    data['eligible'] = data[['valid_time','valid_probabilities','valid_result']].all(axis=1)
    matched = data[data.eligible]
    if matched.empty:
        return data,pd.DataFrame(columns=['reference','n','delta','low','high'])
    y = matched.target.map(dict(zip(CLASSES,range(3)))).to_numpy(dtype=int)
    weeks = kickoff[matched.index].dt.tz_localize(None).dt.to_period('W-SUN').astype(str).to_numpy()
    losses = {name:-np.log(matched[[f'{name}_{c}' for c in CLASSES]].to_numpy(dtype=float)[np.arange(len(y)),y])
              for name in MODELS}
    rows = []
    for ref in ['baseline','market']:
        delta = losses['candidate']-losses[ref]
        # A single calendar week gives a degenerate bootstrap distribution.
        low,high = interval(delta,weeks) if len(np.unique(weeks))>1 else (np.nan,np.nan)
        rows.append(dict(reference=ref,n=len(y),delta=delta.mean(),low=low,high=high))
    return data,pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['plan','forecasts','results','output']:
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    coverage,metrics = score(*(pd.read_csv(path) for path in [args.plan,args.forecasts,args.results]))
    args.output.mkdir(parents=True,exist_ok=True)
    coverage.to_csv(args.output/'coverage.csv',index=False,lineterminator='\n')
    metrics.to_csv(args.output/'metrics.csv',index=False,lineterminator='\n')
    print(f'Matched fixtures: {coverage.eligible.sum()}/{len(coverage)}')
    print(metrics.to_string(index=False))


if __name__ == '__main__':
    main()
