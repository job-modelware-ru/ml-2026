"""Compare team history with known-XI features on the same later fixtures."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from advanced_experiment import probabilities
from draw_experiment import decisions, evaluate
from experiment import CLASSES, FEATURES, ROOT
from import_lineups import KEYS, NAMES, digest
from market_residual import encode, individual_loss, interval
from transfer_experiment import new_classifier

LINEUP = {name: [name+'_diff', name+'_mean'] for name in NAMES}
ROTATION = LINEUP['continuity'] + LINEUP['selection']
PLAYER = LINEUP['production'] + LINEUP['residual'] + LINEUP['experience']
GROUPS = {'baseline': FEATURES, 'rotation': FEATURES + ROTATION,
          'players': FEATURES + PLAYER, 'full_lineup': FEATURES + ROTATION + PLAYER}


def main():
    out = ROOT/'results/lineups'
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT/'data/lineup_features.csv'
    manifest_path = ROOT/'data/lineup_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if digest(path) != manifest['sha256']:
        raise ValueError('Lineup data do not match the import manifest')
    data = pd.read_csv(path, parse_dates=['date'])
    data = data[data.lineup_complete & (data.season > '2019-2020')].copy()
    if data.duplicated(KEYS).any() or not np.isfinite(data[GROUPS['full_lineup']]).all().all():
        raise ValueError('Invalid lineup features')
    fit, val, test = data[data.season < '2024-2025'], data[data.season == '2024-2025'], data[data.season == '2025-2026']
    assert fit.date.max() < val.date.min() and val.date.max() < test.date.min()
    train = pd.concat([fit,val], ignore_index=True)
    forecasts, tuning, scores, predictions = {}, [], [], []
    for group, columns in GROUPS.items():
        candidates = []
        for c in [.1,1.,10.]:
            candidate = new_classifier(c).fit(fit[columns],fit.target)
            loss = log_loss(val.target,probabilities(candidate,val[columns]),labels=CLASSES)
            tuning.append({'model':group,'C':c,'validation_log_loss':loss})
            candidates.append((loss,c))
        c = min(candidates)[1]
        forecasts[group] = probabilities(new_classifier(c).fit(train[columns],train.target),test[columns])
        tuning[-3:] = [{**r,'selected':r['C']==c} for r in tuning[-3:]]
    y = encode(test)
    weeks = test.date.dt.to_period('W-SUN').astype(str).to_numpy()
    base_loss = individual_loss(forecasts['baseline'],y)
    for group,p in forecasts.items():
        assert (p > 0).all() and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1.)
        delta = individual_loss(p,y)-base_loss
        for league in ['all',*sorted(test.league.unique())]:
            mask = np.ones(len(test),dtype=bool) if league=='all' else (test.league==league).to_numpy()
            low,high = interval(delta[mask],weeks[mask])
            scores.append({'model':group,'league':league,'n':int(mask.sum()),
                           **evaluate(test.target[mask],p[mask],decisions(p[mask])),
                           'delta_log_loss':delta[mask].mean(),'ci95_low':low,'ci95_high':high})
        frame = test[KEYS+['target']].copy().assign(model=group,loss_delta=delta)
        frame[CLASSES] = p
        predictions.append(frame)
    metrics = pd.DataFrame(scores)
    for name,frame in [('metrics',metrics),('tuning',pd.DataFrame(tuning)),('predictions',pd.concat(predictions))]:
        frame.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    paths = [path,manifest_path,ROOT/'docs/lineup_protocol.md',ROOT/'src/lineup_experiment.py',
             ROOT/'src/import_lineups.py',ROOT/'src/experiment.py',ROOT/'requirements.txt']
    run = {'protocol':'1.9','protocol_commit':'84b68f4','run_date':'2026-11-08','groups':GROUPS,
           'primary':'full_lineup vs baseline, pooled matches','split':{name:{'n':len(f),'start':str(f.date.min().date()),'end':str(f.date.max().date())}
                         for name,f in [('fit',fit),('validation',val),('test',test)]},
           'sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in paths}}
    (out/'run.json').write_text(json.dumps(run,indent=2)+'\n',encoding='utf-8',newline='\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot = metrics[(metrics.league=='all') & (metrics.model!='baseline')].reset_index(drop=True)
    fig,ax = plt.subplots(figsize=(8,3.3))
    y_pos = np.arange(len(plot))
    ax.errorbar(plot.delta_log_loss,y_pos,xerr=[plot.delta_log_loss-plot.ci95_low,plot.ci95_high-plot.delta_log_loss],
                fmt='o',color='#276558',capsize=4)
    ax.axvline(0,color='#777777',linestyle='--',linewidth=1)
    ax.set_yticks(y_pos,['Сыгранность','Показатели игроков','Все признаки состава'])
    ax.invert_yaxis()
    ax.set_xlabel('Разница log loss относительно Elo + формы (меньше — лучше)')
    ax.set_title(f'Сезон 2025/26 · {len(test):,} матчей · 95% недельные интервалы')
    fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=170)
    plt.close(fig)
    print(pd.DataFrame(tuning).to_string(index=False))
    print(metrics[['model','league','n','log_loss','accuracy','brier','delta_log_loss','ci95_low','ci95_high']].to_string(index=False))


if __name__ == '__main__':
    main()
