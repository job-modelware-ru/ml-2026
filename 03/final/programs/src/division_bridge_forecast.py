"""Replay the archived v9 forecast after deleting all current-day observations."""
import argparse
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS
from categorical_boosting import NUMERIC
from division_market_state import division_history,transition_flags
from division_market_experiment import VARIANTS,apply
from predictive_goal_forecast import replay as baseline_replay
from multihorizon_experiment import forecast


def replay(league,date,home,away):
    day=pd.Timestamp(date);out=ROOT/'results/division_bridge'
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date'])
    fixture=data[data.focal&(data.league==league)&(data.date==day)&(data.home==home)&(data.away==away)]
    if len(fixture)!=1:raise ValueError('Expected one archived focal fixture')
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==fixture.season.iloc[0])
    selection=setting['selection'];history=data[(data.league==league)&(data.date<=day)].copy()
    flags=transition_flags(history);flag=flags[(flags.date==day)&(flags.home==home)&(flags.away==away)].iloc[0]
    active=selection['variant_index']>=0 and (selection['policy']=='all' or bool(flag.transfer_gate))
    counts={}
    if not active:
        previous=baseline_replay(league,date,home,away)
        p=np.array([previous['probabilities'][c] for c in CLASSES]);source='v8_fallback'
    else:
        variant=VARIANTS[selection['variant_index']];mask=history.date==day
        history.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals']]=np.nan
        history.loc[mask,'inverse_valid']=False
        # Only the requested row needs output; all earlier rows still update the filter.
        history['focal']=mask&(history.home==home)&(history.away==away)
        state,_,_=division_history(history,setting['state_config'],variant['division_gap'],variant['include_lower'])
        row=state.iloc[0];point=row[['state_A','state_D','state_H']].to_numpy(dtype=float)[None,:]
        counts={k:int(row[k]) for k in ['home_top_history','away_top_history','home_lower_history','away_lower_history']}
        if selection['weight']==1:
            base=np.zeros((1,3))
        else:
            features=pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv',parse_dates=['date'])
            scores=data[data.focal][KEYS+['home_goals','away_goals']]
            features=features.merge(scores,on=KEYS,validate='one_to_one').sort_values(['date','league','home','away'])
            train=features[(features.date<day.to_period('M').start_time)&(features.season>'2019-2020')]
            target=features[(features.league==league)&(features.date==day)&(features.home==home)&(features.away==away)]
            base=forecast(train,target[KEYS+NUMERIC],NUMERIC,SimpleNamespace(C=.01,alpha=1.,score_weight=.5))
        p=apply(point,base,np.zeros((1,3)),np.ones(1,dtype=bool),selection['weight'],selection['temperature'],'all')[0]
        source=variant['name']
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    if len(expected)!=1:raise ValueError('Archived evaluated fixture required')
    np.testing.assert_allclose(p,expected[[f'bridge_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v9.0 division bridge',league=league,date=date,home=home,away=away,
        probabilities={c:float(v) for c,v in zip(CLASSES,p)},actual_source=source,selection=selection,
        transfer_gate=bool(flag.transfer_gate),prior_market_counts=counts,
        all_current_day_observations_removed=True,replay_matches_saved=True,retrospective=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
