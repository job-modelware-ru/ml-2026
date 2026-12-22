"""Rebuild all five experts and apply previously selected pool weights."""
import argparse
import json
import numpy as np
from experiment import ROOT,CLASSES
from context_goal_forecast import replay as context
from joint_goal_forecast import replay as joint
from dynamic_market_forecast import replay as market_state
from market_student_forecast import replay as teacher
from market_opinion_pool import load_forecasts,combine,MEMBERS
from joint_goal_experiment import load_data
from categorical_boosting import NUMERIC
from multihorizon_experiment import forecast
from import_lineups import KEYS
from types import SimpleNamespace
import pandas as pd


def replay(league,date,home,away):
    arguments=dict(league=league,date=date,home=home,away=away)
    rebuilt={'context':context(**arguments),'joint':joint(**arguments,expanded=True),
             'state_market':market_state(**arguments),'teacher':teacher(**arguments)}
    data=load_data();features=pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv',parse_dates=['date'])
    features=features.merge(data[KEYS+['home_goals','away_goals']],on=KEYS,validate='one_to_one').sort_values(['date','league','home','away'])
    cutoff=pd.Timestamp(date).to_period('M').start_time
    train=features[(features.date<cutoff)&(features.season>'2019-2020')]
    row=features[(features.league==league)&(features.date==pd.Timestamp(date))&(features.home==home)&(features.away==away)]
    base=forecast(train,row[KEYS+NUMERIC],NUMERIC,SimpleNamespace(C=.01,alpha=1.,score_weight=.5))[0]
    experts=np.stack([base if m=='backbone' else np.array([rebuilt[m]['probabilities'][c] for c in CLASSES]) for m in MEMBERS])[None,:,:]
    season=row.season.iloc[0];out=ROOT/'results/market_opinion_pool'
    selection=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==season)['selection']
    p=combine(experts,np.array(selection['weights']),selection['pool'],selection['temperature'])[0]
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    np.testing.assert_allclose(p,expected[[f'ensemble_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v7.1 experimental opinion pool',**arguments,probabilities={c:float(v) for c,v in zip(CLASSES,p)},
        weights=dict(zip(MEMBERS,selection['weights'])),all_experts_retrained_and_verified=True,
        current_fixture_odds_used=False,replay_matches_saved=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
