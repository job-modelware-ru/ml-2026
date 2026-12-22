"""Rebuild the selected predictive/calibrated historical forecast."""
import argparse
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS
from categorical_boosting import NUMERIC
from market_residual import MARKET
from joint_goal_experiment import load_data
from predictive_goal import collect_moments,distribution
from advanced_experiment import temperature_scale
from multihorizon_experiment import forecast


def replay(league,date,home,away):
    out=ROOT/'results/predictive_goal';day=pd.Timestamp(date);data=load_data()
    fixture=data[(data.league==league)&(data.date==day)&(data.home==home)&(data.away==away)]
    if len(fixture)!=1:raise ValueError('Expected one archived fixture')
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==fixture.season.iloc[0])
    selection=setting['selection'];config=setting['state_configuration']
    state_input=data[(data.league==league)&(data.date<=day)].drop(columns=MARKET+['target']).copy();mask=state_input.date==day
    state_input.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals']]=np.nan
    state_input.loc[mask,'inverse_valid']=False
    ms=collect_moments(state_input,config)
    row=ms[(ms.date==day)&(ms.home==home)&(ms.away==away)]
    p_state=distribution(row,selection['scale'],selection['add_noise'],config['market_noise'],setting['degree'])[0]
    features=pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv',parse_dates=['date'])
    features=features.merge(data[KEYS+['home_goals','away_goals']],on=KEYS,validate='one_to_one').sort_values(['date','league','home','away'])
    cutoff=day.to_period('M').start_time;train=features[(features.date<cutoff)&(features.season>'2019-2020')]
    target=features[(features.league==league)&(features.date==day)&(features.home==home)&(features.away==away)]
    base=forecast(train,target[KEYS+NUMERIC],NUMERIC,SimpleNamespace(C=.01,alpha=1.,score_weight=.5))[0]
    p=temperature_scale(((1-selection['weight'])*base+selection['weight']*p_state)[None,:],selection['temperature'])[0]
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    np.testing.assert_allclose(p,expected[[f'predictive_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v8.0 predictive output',league=league,date=date,home=home,away=away,
        probabilities={c:float(v) for c,v in zip(CLASSES,p)},uncertainty_scale=selection['scale'],temperature=selection['temperature'],
        component_weight=selection['weight'],all_current_day_observations_removed=True,replay_matches_saved=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
