"""Rebuild contextual prediction with the target day's observations erased."""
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
from context_goal_state import context_history
from multihorizon_experiment import forecast


def replay(league,date,home,away):
    out=ROOT/'results/context_goal_state';day=pd.Timestamp(date);data=load_data()
    fixture=data[(data.league==league)&(data.date==day)&(data.home==home)&(data.away==away)]
    if len(fixture)!=1:raise ValueError('Expected one archived fixture')
    selection=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==fixture.season.iloc[0])
    config=selection['policies']['context'];fields=['process','market_noise','xg_weight','conversion_std','venue_std','goal_weight']
    inputs=data[(data.league==league)&(data.date<=day)].drop(columns=MARKET+['target']).copy();mask=inputs.date==day
    inputs.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals']]=np.nan
    inputs.loc[mask,'inverse_valid']=False
    states,_=context_history(inputs,**{k:config[k] for k in fields})
    row=states[(states.date==day)&(states.home==home)&(states.away==away)]
    p_state=row[[f'state_{c}' for c in CLASSES]].to_numpy()[0]
    features=pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv',parse_dates=['date'])
    features=features.merge(data[KEYS+['home_goals','away_goals']],on=KEYS,validate='one_to_one').sort_values(['date','league','home','away'])
    cutoff=day.to_period('M').start_time;train=features[(features.date<cutoff)&(features.season>'2019-2020')]
    target=features[(features.league==league)&(features.date==day)&(features.home==home)&(features.away==away)]
    p_base=forecast(train,target[KEYS+NUMERIC],NUMERIC,SimpleNamespace(C=.01,alpha=1.,score_weight=.5))[0]
    p=(1-config['weight'])*p_base+config['weight']*p_state
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    np.testing.assert_allclose(p,expected[[f'context_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v7.0 contextual goal state ensemble',league=league,date=date,home=home,away=away,
        probabilities={c:float(v) for c,v in zip(CLASSES,p)},state_weight=config['weight'],state_configuration={k:config[k] for k in fields},
        pure_state_goal_rates=dict(home=float(row.home_rate.iloc[0]),away=float(row.away_rate.iloc[0])),
        backbone_cutoff=str(cutoff.date()),n_backbone_train=len(train),all_current_day_prices_xg_goals_removed=True,replay_matches_saved=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
