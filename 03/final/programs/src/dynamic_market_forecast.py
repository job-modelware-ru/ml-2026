"""Rebuild a historical state forecast with current-day prices removed."""
import argparse
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from experiment import ROOT, CLASSES
from import_lineups import KEYS
from market_residual import MARKET
from market_closing_history import CLOSING
from dynamic_market_state import history_forecasts
from categorical_boosting import NUMERIC
from multihorizon_experiment import forecast


def replay(league, date, home, away):
    out = ROOT/'results/dynamic_market'; day = pd.Timestamp(date)
    prices = pd.read_csv(ROOT/'data/market_state_history.csv', parse_dates=['date'])
    fixture = prices[(prices.league==league) & (prices.date==day) & (prices.home==home) & (prices.away==away)]
    if len(fixture)!=1:
        raise ValueError('Expected exactly one archived fixture')
    season = fixture.season.iloc[0]
    selection = next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==season)
    config = selection['policies']['dynamic']
    state_input = prices[(prices.league==league) & (prices.date<=day)].copy()
    state_input.loc[state_input.date==day, MARKET+CLOSING] = np.nan
    state, _ = history_forecasts(state_input, config['process'], config['noise'], config['source'])
    row = state[(state.date==day) & (state.home==home) & (state.away==away)]
    prefix = 'integrated' if config['integrated'] else 'plugin'
    p_state = row[[f'{prefix}_{c}' for c in CLASSES]].to_numpy()[0]
    features = pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv', parse_dates=['date'])
    scores = pd.read_csv(ROOT/'data/enriched_matches.csv', parse_dates=['date'])
    features = features.merge(scores[KEYS+['home_goals','away_goals']], on=KEYS, validate='one_to_one')
    features = features.sort_values(['date','league','home','away'])
    cutoff = day.to_period('M').start_time
    train = features[(features.date<cutoff) & (features.season>'2019-2020')]
    target = features[(features.league==league) & (features.date==day) & (features.home==home) & (features.away==away)]
    inference = target[KEYS+NUMERIC].copy()
    p_base = forecast(train, inference, NUMERIC, SimpleNamespace(C=.01,alpha=1.,score_weight=.5))[0]
    probability = (1-config['weight'])*p_base+config['weight']*p_state
    saved = pd.read_csv(out/'predictions.csv')
    expected = saved[(saved.league==league) & (saved.date==date) & (saved.home==home) & (saved.away==away)]
    np.testing.assert_allclose(probability, expected[[f'dynamic_{c}' for c in CLASSES]].to_numpy()[0], atol=1e-10, rtol=0)
    return dict(model='v5.0 joint dynamic market state', league=league,date=date,home=home,away=away,
        probabilities={c:float(p) for c,p in zip(CLASSES,probability)},
        state_source=config['source'], state_weight=config['weight'],
        state_last_price_date=str(state_input[state_input.date<day].date.max().date()),
        backbone_training_cutoff=str(cutoff.date()), backbone_last_training_date=str(train.date.max().date()),
        n_backbone_training=len(train), all_current_day_prices_removed=True,
        current_fixture_outcome_used=False, replay_matches_saved=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['league','date','home','away']:
        parser.add_argument(f'--{field}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
