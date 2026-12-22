"""Rebuild past-only observer, covariance scale and the selected calibrated filter."""
import argparse
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from calibrated_dynamics import history,scale_curve
from player_market import correct
from transfer_shock_forecast import replay as baseline_replay


def replay(league,date,home,away):
    out=ROOT/'results/calibrated_dynamics';day=pd.Timestamp(date);saved=pd.read_csv(out/'predictions.csv')
    expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    if len(expected)!=1:raise ValueError('One evaluated archived fixture required')
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==expected.season.iloc[0]);choice=setting['selection']
    previous=baseline_replay(league,date,home,away);base=np.array([[previous['probabilities'][c] for c in CLASSES]])
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);data=data[(data.league==league)&(data.date<=day)].copy();mask=data.date==day
    data.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals','source_p_A','source_p_D','source_p_H']]=np.nan;data.loc[mask,'inverse_valid']=False
    variant=setting['source_variant'];config=setting['source_state_config'];source,_,observed=history(data,config,variant,'observer')
    calendar=data if variant['include_lower'] else data[data.division==1];curve=scale_curve(observed,calendar)
    family=choice['family'] if choice['candidate']>=0 else 'gaussian';jump_std=choice.get('jump_std',0.);hazard=choice.get('hazard',0.)
    state,audit,trace=history(data,config,variant,'calibrated',curve,jump_std,hazard,family)
    wanted=(source.date==day)&(source.home==home)&(source.away==away);changed=(state.date==day)&(state.home==home)&(state.away==away)
    rates=np.log(source.loc[wanted,['home_rate','away_rate']].to_numpy());new=np.log(state.loc[changed,['home_rate','away_rate']].to_numpy());p=correct(base,rates,new-rates,choice['gain'])[0]
    current=curve[curve.month==str(day.to_period('M'))].iloc[0].to_dict();stored=pd.read_csv(out/'scale_curve.csv')
    expected_scale=stored[(stored.test_season==expected.season.iloc[0])&(stored.league==league)&(stored.month==str(day.to_period('M')))].scale.iloc[0]
    np.testing.assert_allclose(current['scale'],expected_scale,atol=1e-10,rtol=0)
    np.testing.assert_allclose(p,expected[[f'calibrated_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    current={k:(None if pd.isna(v) else v) for k,v in current.items()}
    return dict(model='v13.1 past-price calibrated dynamics',league=league,date=date,home=home,away=away,probabilities={c:float(v) for c,v in zip(CLASSES,p)},
        previous_probabilities=previous['probabilities'],selection=choice,monthly_covariance_scale=current,state_audit=audit,lograte_delta=(new-rates)[0].tolist(),
        state_change_used_in_primary=bool(choice['gain']),all_current_day_prices_XI_minutes_statuses_goals_xg_removed=True,
        scale_matches_saved=True,replay_matches_saved=True,independent_confirmation=False,retrospective=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
