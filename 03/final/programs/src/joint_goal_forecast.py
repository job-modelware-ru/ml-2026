"""Rebuild a unified goal-state forecast with all current observations removed."""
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
from joint_goal_state import joint_history
from multihorizon_experiment import forecast


def replay(league,date,home,away,expanded=False):
    out=ROOT/('results/joint_goal_ranges' if expanded else 'results/joint_goal_state');day=pd.Timestamp(date)
    data=load_data();fixture=data[(data.league==league)&(data.date==day)&(data.home==home)&(data.away==away)]
    if len(fixture)!=1:raise ValueError('Expected exactly one archived fixture')
    selection=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==fixture.season.iloc[0])
    config=selection['policies']['joint'];settings={k:config[k] for k in ['process','market_noise','xg_weight']}
    state_input=data[(data.league==league)&(data.date<=day)].drop(columns=MARKET+['home_goals','away_goals','target']).copy()
    mask=state_input.date==day
    state_input.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg']]=np.nan
    state_input.loc[mask,'inverse_valid']=False
    states,_=joint_history(state_input,**settings)
    row=states[(states.date==day)&(states.home==home)&(states.away==away)]
    p_state=row[[f'state_{c}' for c in CLASSES]].to_numpy()[0]
    features=pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv',parse_dates=['date'])
    features=features.merge(data[KEYS+['home_goals','away_goals']],on=KEYS,validate='one_to_one')
    features=features.sort_values(['date','league','home','away']);cutoff=day.to_period('M').start_time
    train=features[(features.date<cutoff)&(features.season>'2019-2020')]
    target=features[(features.league==league)&(features.date==day)&(features.home==home)&(features.away==away)]
    p_base=forecast(train,target[KEYS+NUMERIC],NUMERIC,SimpleNamespace(C=.01,alpha=1.,score_weight=.5))[0]
    probability=(1-config['weight'])*p_base+config['weight']*p_state
    saved=pd.read_csv(out/'predictions.csv')
    expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    np.testing.assert_allclose(probability,expected[[f'joint_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    past=state_input[state_input.date<day]
    return dict(model=('v6.1' if expanded else 'v6.0')+' joint market and xG attack-defense',league=league,date=date,home=home,away=away,
        probabilities={c:float(v) for c,v in zip(CLASSES,probability)},state_weight=config['weight'],xg_weight=config['xg_weight'],
        pure_state_goal_rates=dict(home=float(row.home_rate.iloc[0]),away=float(row.away_rate.iloc[0])),
        state_last_market_date=str(past.loc[past.inverse_valid,'date'].max().date()),
        state_last_xg_date=str(past.loc[past[['home_xg','away_xg']].notna().all(axis=1),'date'].max().date()),
        backbone_cutoff=str(cutoff.date()),backbone_last_training_date=str(train.date.max().date()),n_backbone_train=len(train),
        all_current_day_prices_and_xg_removed=True,current_fixture_goals_or_target_used=False,replay_matches_saved=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ['league','date','home','away']:parser.add_argument(f'--{field}',required=True)
    parser.add_argument('--expanded',action='store_true')
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
