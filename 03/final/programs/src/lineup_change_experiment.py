"""Evaluate the difference between the observed and usual starting XIs."""
from collections import Counter, defaultdict, deque
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from advanced_experiment import probabilities
from draw_experiment import decisions, evaluate
from dynamic_xg_experiment import COLUMNS, build_ratings
from enriched_features_experiment import all_league_features, load_enriched
from experiment import CLASSES, ROOT
from import_lineups import CACHE, KEYS, align_games, digest, load_players, reference
from lineup_experiment import PLAYER
from lineup_strong_experiment import align, split
from market_gap_experiment import TEAMS, score_probs
from market_residual import encode, individual_loss, interval
from transfer_experiment import new_classifier

CHANGE = ['home_production_change','away_production_change','home_residual_change','away_residual_change']
GROUPS = {'dynamic':COLUMNS, 'absolute':COLUMNS+PLAYER, 'change':COLUMNS+CHANGE, 'both':COLUMNS+PLAYER+CHANGE}


def typical(history):
    observed = [s for s in history if s is not None]
    if len(observed)<3:
        return None
    count = Counter(p for squad in observed for p in squad)
    last = {p:i for i,squad in enumerate(observed) for p in squad}
    return sorted(count,key=lambda p:(-count[p],-last[p],p))[:11]


def build_changes(fixtures, starters, appearances, elo):
    minutes, goals, residual, starts = (defaultdict(float) for _ in range(4))
    history = defaultdict(lambda:deque(maxlen=5))
    rows = []

    def strength(ids):
        return np.array([np.mean([(90*goals[p]+90.)/(minutes[p]+450.) for p in ids]),
                         np.mean([residual[p]/(starts[p]+10.) for p in ids])])

    for _,day in fixtures.groupby('date',sort=True):
        updates = []
        for r in day.itertuples():
            clubs = [r.home_club_id,r.away_club_id]
            home,away = [starters.get((r.game_id,c),[]) for c in clubs]
            complete = [len(s)==len(set(s))==11 for s in [home,away]]
            if set(home)&set(away):
                complete = [False,False]
            row = {k:getattr(r,k) for k in KEYS}
            for side,club,squad,valid in zip(['home','away'],clubs,[home,away],complete):
                usual = typical(history[club])
                usable = usual is not None and valid
                production, performance = strength(squad)-strength(usual) if usable else (0.,0.)
                row.update({f'{side}_production_change':production,f'{side}_residual_change':performance,
                            f'{side}_usual_known':usable,
                            f'{side}_changed_players':len(set(squad)-set(usual)) if usable else None})
            rows.append(row)
            expected = 1/(1+10**(-(elo[r.game_id]+80)/400))
            score = 1. if r.home_goals>r.away_goals else .5 if r.home_goals==r.away_goals else 0.
            updates.append((r,home if complete[0] else None,away if complete[1] else None,score-expected))
        for r,h,a,delta in updates:
            for club,squad,adjustment in [(r.home_club_id,h,delta),(r.away_club_id,a,-delta)]:
                history[club].append(squad)
                for p in squad or []:
                    residual[p] += adjustment
                    starts[p] += 1
            for p,m,g in appearances.get(r.game_id,[]):
                minutes[p] += m
                goals[p] += g
    return pd.DataFrame(rows)


def import_changes():
    manifest = json.loads((ROOT/'data/lineup_manifest.json').read_text(encoding='utf-8'))
    for name,meta in manifest['sources'].items():
        if digest(CACHE/name) != meta['sha256']:
            raise ValueError(f'Wrong source snapshot: {name}')
    fixtures,_ = align_games(pd.read_csv(CACHE/'games.csv.gz'),reference(CACHE))
    lineups, appearances = load_players(CACHE,fixtures)
    fixtures.date = pd.to_datetime(fixtures.date)
    old = pd.read_csv(ROOT/'data/lineup_features.csv',parse_dates=['date'])
    elo = fixtures[KEYS+['game_id']].merge(old[KEYS+['elo_diff']],on=KEYS,validate='one_to_one').set_index('game_id').elo_diff
    if len(elo)!=len(fixtures):
        raise ValueError('Historical Elo and fixtures differ')
    frame = build_changes(fixtures,lineups,appearances,elo).sort_values(KEYS)
    frame.to_csv(ROOT/'data/lineup_changes.csv',index=False,lineterminator='\n')


def fit_score(train, columns, alpha):
    def build():
        encoder = ColumnTransformer([('history',StandardScaler(),columns),('teams',OneHotEncoder(handle_unknown='ignore'),TEAMS)])
        return make_pipeline(encoder,PoissonRegressor(alpha=alpha,max_iter=1000,tol=1e-8))
    return tuple(build().fit(train,train[target]) for target in ['home_goals','away_goals'])


def run():
    out = ROOT/'results/lineup_changes'
    out.mkdir(parents=True,exist_ok=True)
    team = all_league_features(load_enriched())
    lineup = pd.read_csv(ROOT/'data/lineup_features.csv',parse_dates=['date'])
    data = align(team,lineup)
    changes = pd.read_csv(ROOT/'data/lineup_changes.csv',parse_dates=['date'])
    data = data.merge(changes,on=KEYS,how='left',validate='one_to_one')
    if not np.isfinite(data[CHANGE]).all().all():
        raise ValueError('Missing or invalid lineup-change features')
    config = pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    variants = {eta:data.merge(build_ratings(team,eta),on=KEYS,validate='one_to_one') for eta in config.eta.unique()}
    forecasts,splits = [],[]
    for row in config.itertuples():
        fit,val,test = split(variants[row.eta],row.season)
        train = pd.concat([fit,val],ignore_index=True)
        splits.append({'season':row.season,'n_train':len(train),'n_test':len(test),'train_end':str(train.date.max().date()),
                       'test_start':str(test.date.min().date()),'eta':row.eta,'C':row.C,'alpha':row.alpha,'score_weight':row.score_weight})
        y = encode(test)
        for name,cols in GROUPS.items():
            p = probabilities(new_classifier(row.C).fit(train[cols],train.target),test[cols])
            q = score_probs(fit_score(train,cols,row.alpha),test)
            p = (1-row.score_weight)*p+row.score_weight*q
            if name=='dynamic':
                ref = individual_loss(p,y)
            f = test[KEYS+['target','home_usual_known','away_usual_known','home_changed_players','away_changed_players']].copy()
            f = f.assign(model=name,delta=individual_loss(p,y)-ref)
            f[CLASSES] = p
            forecasts.append(f)
    pred = pd.concat(forecasts,ignore_index=True)
    assert len(pred)==3198*len(GROUPS)
    metrics = []
    for scope,g in [('all',pred),*list(pred.groupby('league'))]:
        for model,f in g.groupby('model'):
            p = f[CLASSES].to_numpy()
            weeks = f.date.dt.to_period('W-SUN').astype(str).to_numpy()
            low,high = interval(f.delta.to_numpy(),weeks)
            metrics.append({'scope':scope,'model':model,'n':len(f),**evaluate(f.target,p,decisions(p)),
                            'delta_dynamic':f.delta.mean(),'ci95_low':low,'ci95_high':high})
    result = pd.DataFrame(metrics)
    for name,f in [('predictions',pred),('metrics',result),('splits',pd.DataFrame(splits))]:
        f.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    paths = ['data/enriched_matches.csv','data/lineup_features.csv','data/lineup_manifest.json','data/lineup_changes.csv',
             'results/dynamic_xg/selection.csv','docs/lineup_change_protocol.md','src/lineup_change_experiment.py',
             'src/dynamic_xg_experiment.py','src/import_lineups.py','requirements.txt']
    meta = {'protocol':'2.4','protocol_commit':'6ef6308','run_date':'2026-11-08','n_evaluation':3198,
            'timestamp_matched_market_comparison':False,'sha256':{name:digest(ROOT/name) for name in paths}}
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(result[['scope','model','n','log_loss','accuracy','delta_dynamic','ci95_low','ci95_high']].to_string(index=False))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rebuild',action='store_true',help='Rebuild features from the original cached archive')
    if parser.parse_args().rebuild:
        import_changes()
    run()
