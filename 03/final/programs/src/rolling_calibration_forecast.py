"""Replay a monthly head and its underlying contextual forecast."""
import argparse
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from joint_goal_experiment import load_data
from context_goal_forecast import replay as raw_replay
from predictive_goal_forecast import replay as v8_replay
from rolling_outcome_calibration import raw_frame,backbone,fit,predict


def replay(league,date,home,away):
    out=ROOT/'results/rolling_calibration';arguments=dict(league=league,date=date,home=home,away=away)
    raw=raw_replay(**arguments);data=load_data();day=pd.Timestamp(date)
    fixture=data[(data.league==league)&(data.date==day)&(data.home==home)&(data.away==away)]
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==fixture.season.iloc[0])
    config=setting['selection'];praw=np.array([[raw['probabilities'][c] for c in CLASSES]])
    if config['family']=='v8_fallback':
        v8=v8_replay(**arguments);p=np.array([v8['probabilities'][c] for c in CLASSES]);last_date=None;n_train=0
    elif config['family']=='identity':p=praw[0];last_date=None;n_train=0
    else:
        frame=raw_frame(data,backbone(),setting['state_selection']);cutoff=day.to_period('M').start_time;train=frame[frame.date<cutoff]
        p=predict(fit(train,config),praw)[0];last_date=str(train.date.max().date());n_train=len(train)
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    np.testing.assert_allclose(p,expected[[f'calibrated_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v8.1 monthly calibration',**arguments,probabilities={c:float(v) for c,v in zip(CLASSES,p)},
        family=config['family'],calibration_train_last_date=last_date,n_calibration_train=n_train,
        underlying_context_rebuilt=True,current_fixture_prices_or_labels_used=False,replay_matches_saved=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
