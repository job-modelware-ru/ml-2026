"""Frozen-parameter monthly refits of the independent dynamic ensemble."""
import json
import numpy as np
import pandas as pd
from advanced_experiment import probabilities
from dynamic_xg_experiment import build_ratings, fit_score, COLUMNS
from enriched_features_experiment import all_league_features, load_enriched
from experiment import ROOT, CLASSES
from import_lineups import KEYS, digest
from market_gap_experiment import score_probs, MARKET
from market_residual import encode, individual_loss, interval
from transfer_experiment import new_classifier


def training_before(data, cutoff):
    return data[(data.season > '2019-2020') & (data.date < cutoff)].copy()


def main():
    out = ROOT/'results/monthly_adaptation'
    out.mkdir(parents=True, exist_ok=True)
    team = all_league_features(load_enriched())
    control = pd.read_csv(ROOT/'results/dynamic_xg/predictions.csv', parse_dates=['date'])
    selection = pd.read_csv(ROOT/'results/dynamic_xg/selection.csv')
    forecasts, fits = [], []
    for settings in selection[selection.selected].itertuples():
        data = team.merge(build_ratings(team, settings.eta), on=KEYS, validate='one_to_one')
        test = data[data.season == settings.season].copy()
        test['month'] = test.date.dt.to_period('M')
        for month, batch in test.groupby('month', sort=True):
            cutoff = month.start_time
            train = training_before(data, cutoff)
            assert train.date.max() < cutoff <= batch.date.min()
            lp = probabilities(new_classifier(settings.C).fit(train[COLUMNS], train.target), batch[COLUMNS])
            sp = score_probs(fit_score(train, settings.alpha), batch)
            p = (1-settings.score_weight)*lp+settings.score_weight*sp
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1), 1)
            part = batch[KEYS+['target']].copy()
            part[[f'monthly_{c}' for c in CLASSES]] = p
            part['cutoff'] = cutoff
            forecasts.append(part)
            fits.append(dict(season=settings.season, month=str(month), cutoff=str(cutoff.date()),
                             train_start=str(train.date.min().date()), train_end=str(train.date.max().date()),
                             n_train=len(train), n_test=len(batch), C=settings.C, alpha=settings.alpha,
                             eta=settings.eta, score_weight=settings.score_weight))
            print(settings.season, month, len(train), len(batch), flush=True)
    pred = pd.concat(forecasts, ignore_index=True).merge(
        control[KEYS+['target']+[f'dynamic_{c}' for c in CLASSES]+MARKET],
        on=KEYS+['target'], validate='one_to_one')
    assert len(pred)==3198
    fit_frame = pd.DataFrame(fits)
    first = fit_frame.groupby('season')['month'].min()
    first_mask = pred.date.dt.to_period('M').astype(str) == pred.season.map(first)
    np.testing.assert_allclose(pred.loc[first_mask,[f'monthly_{c}' for c in CLASSES]],
                               pred.loc[first_mask,[f'dynamic_{c}' for c in CLASSES]], atol=1e-8)
    rows=[]
    for scope, group in [('all',pred), *list(pred.groupby('league')), *list(pred.groupby('season'))]:
        y=encode(group)
        p=group[[f'monthly_{c}' for c in CLASSES]].to_numpy()
        q=group[[f'dynamic_{c}' for c in CLASSES]].to_numpy()
        market=group[MARKET].to_numpy()
        weeks=group.date.dt.to_period('W-SUN').astype(str).to_numpy()
        for name, values in [('monthly',p),('dynamic',q),('market',market)]:
            loss=individual_loss(values,y)
            delta=loss-individual_loss(q,y)
            lo,hi=interval(delta,weeks)
            ml,mh=interval(loss-individual_loss(market,y),weeks)
            rows.append(dict(scope=scope,model=name,n=len(group),log_loss=loss.mean(),
                             accuracy=(values.argmax(1)==y).mean(),
                             brier=((values-np.eye(3)[y])**2).sum(1).mean(),
                             delta_dynamic=delta.mean(),ci_low=lo,ci_high=hi,
                             delta_market=(loss-individual_loss(market,y)).mean(),market_low=ml,market_high=mh,
                             changed_decision_share=(p.argmax(1)!=q.argmax(1)).mean(),
                             mean_probability_shift=np.abs(p-q).sum(1).mean()/2))
    metrics=pd.DataFrame(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shown=metrics[metrics.model=='monthly'].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(9,5))
    x=shown.delta_dynamic.to_numpy()
    ax.errorbar(x,range(len(shown)),xerr=[x-shown.ci_low.to_numpy(),shown.ci_high.to_numpy()-x],
                fmt='o',capsize=4,color='#277da1')
    ax.set_yticks(range(len(shown)),shown.scope)
    ax.axvline(0,color='black',lw=1)
    ax.set_xlabel('Monthly minus seasonal ensemble: log loss (lower is better)')
    ax.set_title('Monthly adaptation: paired 95% weekly bootstrap intervals')
    ax.grid(axis='x',alpha=.2)
    fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=180)
    plt.close(fig)
    for name, frame in [('predictions',pred),('fits',fit_frame),('metrics',metrics)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    paths=['data/enriched_matches.csv','results/dynamic_xg/predictions.csv',
           'results/dynamic_xg/selection.csv','src/monthly_adaptation.py','docs/monthly_adaptation_protocol.md']
    (out/'run.json').write_text(json.dumps(dict(protocol='2.5',protocol_commit='5d23f20',run_date='2026-11-22',
        market_used_in_fit=False,n_matches=len(pred),n_refits=len(fits),first_month_control='passed',
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':
    main()
