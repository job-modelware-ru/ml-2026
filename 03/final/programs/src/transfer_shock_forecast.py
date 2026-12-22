"""Re-fit an archived monthly transfer head after removing every current-day observation."""
import argparse
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS
from transfer_shock import build_features,design,fit_head,predict_head
from player_market import correct
from division_market_state import division_history
from aligned_exposure_forecast import replay as baseline_replay


def replay(league,date,home,away):
    day=pd.Timestamp(date);cutoff=day.to_period('M').start_time;out=ROOT/'results/transfer_shock'
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    if len(expected)!=1:raise ValueError('One evaluated archived fixture required')
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==expected.season.iloc[0]);choice=setting['selection']
    lag=choice.get('lag',7);half=choice.get('half_life',30);alpha=choice.get('alpha',10.)
    previous=baseline_replay(league,date,home,away);base=np.array([[previous['probabilities'][c] for c in CLASSES]])
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);data=data[data.date<=day].copy();mask=data.date==day
    data.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals','source_p_A','source_p_D','source_p_H']]=np.nan;data.loc[mask,'inverse_valid']=False
    focal=data[data.focal].sort_values(['date','league','home','away']).reset_index(drop=True)
    events=pd.read_csv(ROOT/'data/transfer_capital_events.csv',parse_dates=['available_at','announced','value_date']);events=events[events.available_at<day]
    capital=pd.read_csv(ROOT/'results/historical_valuations/features_lag30.csv',parse_dates=['date']);capital=capital[capital.date<=day]
    feature=build_features(focal[KEYS],events,capital,lag,half)
    variant=setting['source_variant'];states,_,_=division_history(data,setting['source_state_config'],variant['division_gap'],variant['include_lower'])
    states=focal[KEYS].merge(states,on=KEYS,validate='one_to_one');rates=np.log(states[['home_rate','away_rate']].to_numpy())
    x=design(feature,rates);target=(focal[['market_log_home_rate','market_log_away_rate']].to_numpy()-rates).reshape(-1)
    train=(focal.date<cutoff).to_numpy();wanted=((focal.league==league)&(focal.date==day)&(focal.home==home)&(focal.away==away)).to_numpy()
    ti=np.flatnonzero(train.repeat(2));ei=np.flatnonzero(wanted.repeat(2));model,info=fit_head(x.iloc[ti],target[ti],focal.date.to_numpy().repeat(2)[ti],cutoff,alpha)
    innovation=predict_head(model,x.iloc[ei]);p=correct(base,rates[wanted],innovation,choice['gain'])[0]
    stored=pd.read_csv(out/f'inputs_lag{lag}_half{half}.csv');sf=stored[(stored.league==league)&(stored.date==date)&(stored.home==home)&(stored.away==away)]
    numeric=[col for col in feature if col not in KEYS];np.testing.assert_allclose(feature.loc[wanted,numeric].to_numpy(dtype=float),sf[numeric].to_numpy(dtype=float),atol=1e-10,rtol=0)
    np.testing.assert_allclose(p,expected[[f'transfer_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v12.0 transfer capital shocks',league=league,date=date,home=home,away=away,probabilities={c:float(v) for c,v in zip(CLASSES,p)},
        previous_probabilities=previous['probabilities'],selection=choice,head_fit=info,lograte_innovation=innovation[0].tolist(),
        head_used_in_primary=bool(choice['gain']),transfer_features_match_saved=True,replay_matches_saved=True,
        all_current_day_prices_XI_minutes_statuses_goals_xg_removed=True,first_publication_and_registration_verified=False,retrospective=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
