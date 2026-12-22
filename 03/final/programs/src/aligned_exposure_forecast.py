"""Replay both learned stages while deleting all observations on the requested day."""
import argparse
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS
from availability_projection import prepare,examples,fit_projection,projected,exposures_from_predictions
from aligned_exposure_experiment import prepare_aligned
from player_market import roster_exposures,designs,fit,predict,correct
from division_market_state import division_history
from player_market_forecast import replay as v10_replay
from division_bridge_forecast import replay as v9_replay


def component_audit(actual, expected, active, tolerance=1e-8):
    difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    matches = bool(np.allclose(actual, expected, atol=tolerance, rtol=0))
    if active:
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)
    return dict(component_max_absolute_difference=difference,
                component_matches_saved=matches, component_tolerance=tolerance)


def replay(league,date,home,away):
    out=ROOT/'results/aligned_exposure';day=pd.Timestamp(date);cutoff=day.to_period('M').start_time
    saved=pd.read_csv(out/'predictions.csv');expected=saved[(saved.league==league)&(saved.date==date)&(saved.home==home)&(saved.away==away)]
    if len(expected)!=1:raise ValueError('One evaluated archived fixture required')
    setting=next(s for s in json.loads((out/'selection.json').read_text()) if s['season']==expected.season.iloc[0]);choice=setting['selection']
    info={};projection_info={};coverage={}
    mode=choice['source'] if choice['gain'] else 'availability'
    previous=v9_replay(league,date,home,away);base=np.array([[previous['probabilities'][c] for c in CLASSES]])
    fixtures,starters,minutes,statuses=prepare();fixtures=fixtures[fixtures.date<=day].copy();past_ids=set(fixtures.loc[fixtures.date<day,'game_id'])
    starters={k:v for k,v in starters.items() if k[0] in past_ids};minutes={k:v for k,v in minutes.items() if k[0] in past_ids};statuses={k:v for k,v in statuses.items() if k[0] in past_ids}
    candidates=examples(fixtures,starters,minutes,statuses);model,projection_info=fit_projection(candidates[candidates.date<cutoff],cutoff,mode=='availability')
    now=candidates[candidates.date==day];exposure=exposures_from_predictions(now,projected(model,now),len(fixtures))
    cached_fixtures,_,cached_exposures,_,bounds=prepare_aligned()
    pd.testing.assert_frame_equal(fixtures[KEYS].reset_index(drop=True),cached_fixtures.iloc[:len(fixtures)][KEYS].reset_index(drop=True))
    historical=cached_exposures[mode][:len(fixtures)]
    for i in np.flatnonzero((fixtures.date==day).to_numpy()):historical[i]=exposure[i]
    relevant=bounds[(pd.to_datetime(bounds.cutoff)<=cutoff)&(bounds.n_train>0)]
    if not (pd.to_datetime(relevant.train_end)<pd.to_datetime(relevant.cutoff)).all():raise ValueError('Prequential feature cutoff failure')
    current_design=designs(fixtures,historical);price_design=current_design
    data=pd.read_csv(ROOT/'data/division_market_matches.csv',parse_dates=['date']);data=data[data.date<=day].copy();mask=data.date==day
    data.loc[mask,['market_log_home_rate','market_log_away_rate','home_xg','away_xg','home_goals','away_goals','source_p_A','source_p_D','source_p_H']]=np.nan;data.loc[mask,'inverse_valid']=False
    variant=setting['source_variant'];state,_,_=division_history(data,setting['source_state_config'],variant['division_gap'],variant['include_lower'])
    frame=fixtures[KEYS].merge(data[data.focal],on=KEYS,validate='one_to_one');state=frame[KEYS].merge(state,on=KEYS,validate='one_to_one');rates=np.log(state[['home_rate','away_rate']].to_numpy())
    target=(frame[['market_log_home_rate','market_log_away_rate']].to_numpy()-rates).reshape(-1);train=(frame.date<cutoff).to_numpy()
    wanted=((frame.league==league)&(frame.date==day)&(frame.home==home)&(frame.away==away)).to_numpy();train_rows=np.flatnonzero(train.repeat(2));infer_rows=np.flatnonzero(wanted.repeat(2))
    ridge,info=fit([price_design[i] for i in train_rows],target[train_rows],frame.date.to_numpy().repeat(2)[train_rows],cutoff,1.,1095)
    innovation=predict(ridge,[current_design[i] for i in infer_rows])
    index=int(np.flatnonzero(wanted)[0]);coverage={side:int(((now.fixture_index==index)&(now.side==side)).sum()) for side in ['home','away']}
    saved_features=pd.read_csv(out/'features.csv')
    sf=saved_features[(saved_features.league==league)&(saved_features.date==date)&(saved_features.home==home)&(saved_features.away==away)]
    audit=component_audit(innovation[0],sf[[f'{mode}_home_innovation',f'{mode}_away_innovation']].to_numpy()[0],bool(choice['gain']))
    if choice['gain']:
        p=correct(base,rates[wanted],innovation,choice['gain'])[0]
    else:
        retained=v10_replay(league,date,home,away);p=np.array([retained['probabilities'][c] for c in CLASSES])
    np.testing.assert_allclose(p,expected[[f'projection_{c}' for c in CLASSES]].to_numpy()[0],atol=1e-10,rtol=0)
    return dict(model='v11.1 aligned prequential exposure',league=league,date=date,home=home,away=away,
        probabilities={c:float(v) for c,v in zip(CLASSES,p)},selection=choice,minute_projection_fit=projection_info,market_rating_fit=info,
        candidate_counts=coverage,component_replay_mode=mode,**audit,component_used_in_primary=bool(choice['gain']),historical_exposure_cache_future_removed=True,all_current_day_statuses_XI_minutes_prices_goals_xg_removed=True,replay_matches_saved=True,
        historical_publication_timestamp_verified=False,retrospective=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['league','date','home','away']:parser.add_argument(f'--{k}',required=True)
    print(json.dumps(replay(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
