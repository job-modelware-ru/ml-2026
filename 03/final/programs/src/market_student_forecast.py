"""Rebuild the expanded market student for one archived historical fixture."""
import argparse
import json
import numpy as np
import pandas as pd
from experiment import ROOT, CLASSES
from market_distillation import FEATURES, CATEGORICAL, new_tree, tree_pool, from_ratios


def replay(league, date, home, away):
    out = ROOT/'results/expanded_market_teacher'
    frame = pd.read_csv(out/'features.csv', parse_dates=['date'])
    row = frame[(frame.league==league) & (frame.date==pd.Timestamp(date)) & (frame.home==home) & (frame.away==away)]
    if len(row)!=1:
        raise ValueError('Expected exactly one historical fixture')
    season = row.season.iloc[0]
    selection = next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==season)
    cutoff = pd.Timestamp(date).to_period('M').start_time
    train = frame[(frame.season>'2019-2020') & (frame.date<cutoff)].sort_values(['date', 'league', 'home', 'away'])
    assert train.date.max()<cutoff<=row.date.iloc[0]
    config = selection['tree']; m = new_tree(config, config['iterations'])
    m.fit(tree_pool(train, True), use_best_model=False)
    inference = row[FEATURES+CATEGORICAL].copy()
    probability = from_ratios(m.predict(tree_pool(inference)))[0]
    saved = pd.read_csv(out/'predictions.csv')
    expected = saved[(saved.league==league) & (saved.date==date) & (saved.home==home) & (saved.away==away)]
    np.testing.assert_allclose(probability, expected[[f'tree_{c}' for c in CLASSES]].to_numpy()[0], atol=1e-12)
    return dict(model='v4.2 historical market student', league=league, date=date, home=home, away=away,
        probabilities={c:float(p) for c,p in zip(CLASSES, probability)},
        training_cutoff=str(cutoff.date()), training_last_date=str(train.date.max().date()),
        n_train=len(train), current_fixture_odds_used=False, historical_market_labels_used=True,
        replay_matches_saved=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ['league', 'date', 'home', 'away']:
        parser.add_argument(f'--{option}', required=True)
    print(json.dumps(replay(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
