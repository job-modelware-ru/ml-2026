"""Replay a genuinely past-trained v2.5 historical forecast without market inputs."""
import argparse
import json
import numpy as np
import pandas as pd
from advanced_experiment import probabilities
from dynamic_xg_experiment import build_ratings,COLUMNS,fit_score
from enriched_features_experiment import all_league_features,load_enriched
from experiment import ROOT,CLASSES
from market_gap_experiment import score_probs
from monthly_adaptation import training_before
from transfer_experiment import new_classifier


def replay(league,date,home,away):
    date=pd.Timestamp(date)
    raw=load_enriched()
    selected=raw[(raw.league==league)&(raw.date==date)&(raw.home==home)&(raw.away==away)]
    if len(selected)!=1:raise ValueError('Expected exactly one known historical fixture')
    season=selected.iloc[0].season
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    rows=settings[settings.season==season]
    if len(rows)!=1:raise ValueError('Replay supports evaluated seasons 2022/23–2024/25')
    s=rows.iloc[0]
    # Discard later raw observations before feature computation as an additional guard.
    data=all_league_features(raw[raw.date<=date].copy())
    data=data.merge(build_ratings(data,s.eta),on=['league','season','date','home','away'],validate='one_to_one')
    batch=data[(data.league==league)&(data.date==date)&(data.home==home)&(data.away==away)]
    cutoff=date.to_period('M').start_time
    train=training_before(data,cutoff)
    lp=probabilities(new_classifier(s.C).fit(train[COLUMNS],train.target),batch[COLUMNS])
    sp=score_probs(fit_score(train,s.alpha),batch)
    p=(1-s.score_weight)*lp+s.score_weight*sp
    saved=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv')
    reference=saved[(saved.league==league)&(saved.date==str(date.date()))&(saved.home==home)&(saved.away==away)]
    np.testing.assert_allclose(p[0],reference[[f'monthly_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-8)
    return dict(version='2.5',mode='historical_replay',league=league,date=str(date.date()),home=home,away=away,
        train_end=str(train.date.max().date()),cutoff=str(cutoff.date()),n_train=len(train),
        probabilities={c:float(p[0,i]) for i,c in enumerate(CLASSES)},
        decision=CLASSES[int(p[0].argmax())],saved_forecast_verified=True,market_used=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['league','date','home','away']:parser.add_argument('--'+name,required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
