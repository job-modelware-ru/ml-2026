"""Rebuild a historical player-market forecast with no current-day XI or observations."""
import argparse
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS
from player_market import load_rosters,roster_exposures,designs,fit,predict,correct
from division_market_state import division_history
from division_bridge_forecast import replay as baseline_replay


def replay(league,date,home,away):
    day=pd.Timestamp(date);cutoff=day.to_period('M').start_time;out=ROOT/'results/player_market'
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    if len(expected)!=1:raise ValueError('Expected one archived evaluated fixture')
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==expected.season.iloc[0])
    choice=setting['selection'];previous=baseline_replay(league,date,home,away)
    baseline=np.array([[previous['probabilities'][c] for c in CLASSES]])
    if choice['gain']==0:
        p=baseline[0];audit=dict(n_rows=0,train_end=None,cutoff=str(cutoff.date()));coverage={};innovation=[0.,0.]
    else:
        fixtures,starters=load_rosters();fixtures=fixtures[fixtures.date<=day].copy()
        current_ids=set(fixtures.loc[fixtures.date==day,'game_id']);starters={k:v for k,v in starters.items() if k[0] not in current_ids}
        exposures,cov=roster_exposures(fixtures,starters)
        data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);data=data[data.date<=day].copy();mask=data.date==day
        data.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals','source_p_A','source_p_D','source_p_H']]=np.nan
        data.loc[mask,'inverse_valid']=False
        variant=setting['source_variant'];states,_,_=division_history(data,setting['source_state_config'],variant['division_gap'],variant['include_lower'])
        frame=fixtures[KEYS+['game_id','home_club_id','away_club_id']].merge(data[data.focal],on=KEYS,validate='one_to_one')
        states=frame[KEYS].merge(states,on=KEYS,validate='one_to_one');rates=np.log(states[['home_rate','away_rate']].to_numpy())
        targets=(frame[['market_log_home_rate','market_log_away_rate']].to_numpy()-rates).reshape(-1)
        train=(frame.date<cutoff).to_numpy();target=((frame.league==league)&(frame.date==day)&(frame.home==home)&(frame.away==away)).to_numpy()
        rows=designs(frame,exposures['actual']);inference=designs(frame,exposures[choice['roster']]);indices=np.flatnonzero(train.repeat(2))
        model,audit=fit([rows[i] for i in indices],targets[indices],frame.date.to_numpy().repeat(2)[indices],cutoff,choice['player_alpha'],choice['half_life'])
        innovation=predict(model,[inference[i] for i in np.flatnonzero(target.repeat(2))])
        p=correct(baseline,rates[target],innovation,choice['gain'])[0];innovation=innovation[0].tolist()
        coverage=cov.loc[target,['home_past_lineups','away_past_lineups','home_last_source_date','away_last_source_date']].iloc[0].to_dict()
    np.testing.assert_allclose(p,expected[[f'player_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v10.0 market-informed past rosters',league=league,date=date,home=home,away=away,
        probabilities={c:float(v) for c,v in zip(CLASSES,p)},v9_probabilities=previous['probabilities'],selection=choice,
        expected_roster_history=coverage,lograte_innovation=innovation,fit=audit,
        all_current_day_observations_and_lineups_removed=True,replay_matches_saved=True,retrospective=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
