"""Incremental lineup value against the enriched team-history baseline."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from advanced_experiment import probabilities
from draw_experiment import decisions, evaluate
from enriched_features_experiment import GROUPS as ENRICHED, all_league_features, load_enriched
from experiment import CLASSES, ROOT
from import_lineups import KEYS, SCORES, digest
from lineup_experiment import PLAYER, ROTATION
from market_residual import encode, individual_loss, interval
from transfer_experiment import new_classifier

GROUPS = {'strong': ENRICHED['full'], 'strong_players': ENRICHED['full'] + PLAYER,
          'strong_lineup': ENRICHED['full'] + PLAYER + ROTATION}
SEASONS = ['2022-2023', '2023-2024', '2024-2025']
ENRICHED_PATH = ROOT/'data/enriched_matches.csv'
LINEUP_PATH = ROOT/'data/lineup_features.csv'


def align(team, lineup):
    lineup = lineup[lineup.season.isin(team.season.unique())]
    joined = team.merge(lineup[KEYS + SCORES + ['target', 'lineup_complete'] + PLAYER + ROTATION],
                        on=KEYS, how='outer', validate='one_to_one', suffixes=('', '_lineup'), indicator=True)
    if not (joined._merge == 'both').all():
        raise ValueError('Lineup and xG calendars do not match on the shared seasons')
    for column in SCORES + ['target']:
        if not (joined[column] == joined[column+'_lineup']).all():
            raise ValueError(f'Lineup and xG disagree: {column}')
    complete = joined[joined.lineup_complete].copy().sort_values(KEYS)
    if not np.isfinite(complete[GROUPS['strong_lineup']]).all().all():
        raise ValueError('Nonfinite model features')
    return complete


def split(data, season):
    previous = sorted(data.season.unique())[sorted(data.season.unique()).index(season)-1]
    fit = data[(data.season > '2019-2020') & (data.season < previous)]
    val, test = data[data.season == previous], data[data.season == season]
    if not (fit.date.max() < val.date.min() and val.date.max() < test.date.min()):
        raise ValueError('Overlapping or empty temporal splits')
    return fit, val, test


def describe(pred, league, season):
    rows = []
    for name, frame in pred.groupby('model', sort=False):
        y, p = encode(frame), frame[CLASSES].to_numpy()
        loss = individual_loss(p,y)
        delta = frame.delta_log_loss.to_numpy()
        weeks = frame.date.dt.to_period('W-SUN').astype(str).to_numpy()
        low,high = interval(delta,weeks)
        rows.append({'model':name,'league':league,'season':season,'n':len(frame),
                     **evaluate(frame.target,p,decisions(p)),
                     'delta_log_loss':delta.mean(),'ci95_low':low,'ci95_high':high})
        assert np.isfinite(loss).all()
    return rows


def main():
    out = ROOT/'results/lineups_strong'
    out.mkdir(parents=True,exist_ok=True)
    manifest_path = ROOT/'data/lineup_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if digest(LINEUP_PATH) != manifest['sha256'] or digest(ENRICHED_PATH) != manifest['baseline_references']['enriched_matches.csv']:
        raise ValueError('Input hashes do not match the lineup audit')
    team = all_league_features(load_enriched(ENRICHED_PATH))
    data = align(team,pd.read_csv(LINEUP_PATH,parse_dates=['date']))
    tuning, forecasts, splits = [], [], []
    for season in SEASONS:
        fit,val,test = split(data,season)
        train = pd.concat([fit,val],ignore_index=True)
        splits.extend({'test_season':season,'part':name,'n':len(f),'start':str(f.date.min().date()),'end':str(f.date.max().date())}
                      for name,f in [('fit',fit),('validation',val),('test',test)])
        y = encode(test)
        for name, columns in GROUPS.items():
            candidates = []
            for c in [.1,1.,10.]:
                model = new_classifier(c).fit(fit[columns],fit.target)
                loss = log_loss(val.target,probabilities(model,val[columns]),labels=CLASSES)
                candidates.append((loss,c))
            c = min(candidates)[1]
            tuning.extend({'test_season':season,'model':name,'C':cc,'validation_log_loss':loss,'selected':cc==c} for loss,cc in candidates)
            model = new_classifier(c).fit(train[columns],train.target)
            p = probabilities(model,test[columns])
            if not (np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1.)):
                raise ValueError('Invalid forecast probabilities')
            if name == 'strong':
                baseline_loss = individual_loss(p,y)
            frame = test[KEYS+['target']].copy().assign(model=name,delta_log_loss=individual_loss(p,y)-baseline_loss)
            frame[CLASSES] = p
            forecasts.append(frame)
    pred = pd.concat(forecasts,ignore_index=True)
    assert len(pred)==3198*len(GROUPS)
    rows = describe(pred,'all','all')
    for league,frame in pred.groupby('league'):
        rows.extend(describe(frame,league,'all'))
    for season,frame in pred.groupby('season'):
        rows.extend(describe(frame,'all',season))
    metrics = pd.DataFrame(rows)
    for name,frame in [('predictions',pred),('metrics',metrics),('tuning',pd.DataFrame(tuning)),('splits',pd.DataFrame(splits))]:
        frame.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    paths = [ENRICHED_PATH,LINEUP_PATH,manifest_path,*[ROOT/p for p in [
        'docs/lineup_strong_protocol.md','src/lineup_strong_experiment.py','src/lineup_experiment.py',
        'src/enriched_features_experiment.py','src/experiment.py','src/market_residual.py','requirements.txt']]]
    meta = {'protocol':'2.0','protocol_commit':'541b09e','run_date':'2026-11-08','features':GROUPS,
            'matched_fixtures':len(team),'complete_fixtures':len(data),'evaluation_fixtures':3198,
            'primary':'strong_lineup minus strong, log loss','bootstrap_repeats':5000,'seed':42,
            'sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in paths}}
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8',newline='\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot = metrics[(metrics.league=='all') & (metrics.model!='strong') & (metrics.season=='all')]
    fig,ax = plt.subplots(figsize=(8,3.2))
    ax.errorbar(plot.delta_log_loss,[0,1],xerr=[plot.delta_log_loss-plot.ci95_low,plot.ci95_high-plot.delta_log_loss],fmt='o',capsize=4,color='#276558')
    ax.axvline(0,color='#777777',linestyle='--')
    ax.set_yticks([0,1],['История игроков','Все признаки состава'])
    ax.set_ylim(1.5,-.5)
    ax.set_title('3 198 матчей · 95% недельные интервалы')
    ax.set_xlabel('Разница log loss к сильной базе (меньше — лучше)')
    fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=170)
    plt.close(fig)
    print(metrics[['model','league','season','n','log_loss','accuracy','delta_log_loss','ci95_low','ci95_high']].to_string(index=False))


if __name__ == '__main__':
    main()
