"""Rebuild the structural jump/diffusion correction without target-day observations."""
import argparse
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS
from jump_goal_state import jump_history
from division_market_state import division_history
from player_market import correct
from transfer_shock_forecast import replay as baseline_replay


def replay(league,date,home,away):
    out=ROOT/'results/jump_goal';day=pd.Timestamp(date);saved=pd.read_csv(out/'predictions.csv')
    expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    if len(expected)!=1:raise ValueError('One evaluated archived fixture required')
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==expected.season.iloc[0]);choice=setting['selection']
    previous=baseline_replay(league,date,home,away);base=np.array([[previous['probabilities'][c] for c in CLASSES]])
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);data=data[(data.league==league)&(data.date<=day)].copy();mask=data.date==day
    data.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals','source_p_A','source_p_D','source_p_H']]=np.nan;data.loc[mask,'inverse_valid']=False
    jump_std=choice.get('jump_std',.1);hazard=choice.get('hazard',.02);family=choice['family'] if choice['candidate']>=0 else 'mixture'
    variant=setting['source_variant'];config=setting['source_state_config']
    changed,audit,trace=jump_history(data,config,variant,jump_std,hazard,family)
    source,_,_=division_history(data,config,variant['division_gap'],variant['include_lower'])
    target=(changed.date==day)&(changed.home==home)&(changed.away==away);old_target=(source.date==day)&(source.home==home)&(source.away==away)
    rates=np.log(source.loc[old_target,['home_rate','away_rate']].to_numpy());new_rates=np.log(changed.loc[target,['home_rate','away_rate']].to_numpy())
    delta=new_rates-rates;p=correct(base,rates,delta,choice['gain'])[0]
    np.testing.assert_allclose(p,expected[[f'jump_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    latest=trace.iloc[-1].to_dict() if len(trace) else {};latest={k:(None if pd.isna(v) else v) for k,v in latest.items()}
    return dict(model='v13.0 structural jump/diffusion state',league=league,date=date,home=home,away=away,
        probabilities={c:float(v) for c,v in zip(CLASSES,p)},previous_probabilities=previous['probabilities'],selection=choice,
        lograte_change=delta[0].tolist(),source_state_audit=audit,last_observed_country_market_day=latest,
        state_change_used_in_primary=bool(choice['gain']),all_current_day_prices_XI_minutes_statuses_goals_xg_removed=True,
        replay_matches_saved=True,independent_confirmation=False,retrospective=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
