"""Paired outcome and source diagnostics for the fixed dynamic-market policy."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from experiment import ROOT, CLASSES
from import_lineups import digest, KEYS
from market_residual import MARKET, encode, individual_loss, interval


def main():
    out = ROOT/'results/dynamic_market'
    metrics = pd.read_csv(out/'metrics.csv'); rows = metrics[metrics.scope=='all'].set_index('model')
    pred = pd.read_csv(out/'predictions.csv', parse_dates=['date']); y = encode(pred)
    weeks = pred.date.dt.to_period('W-SUN').astype(str).to_numpy()
    loss = {name: individual_loss(pred[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y)
            for name in ['dynamic','teacher','early_matched','closing_matched']}
    dt = loss['dynamic']-loss['teacher']; tl, th = interval(dt,weeks)
    ds = loss['closing_matched']-loss['early_matched']; sl, sh = interval(ds,weeks)
    main = rows.loc['dynamic']
    states = pd.read_csv(out/'states.csv',parse_dates=['date'])
    grouped = pred.merge(states[KEYS+['history_min']], on=KEYS, validate='one_to_one')
    grouped['history_band'] = pd.cut(grouped.history_min,[-1,0,4,19,np.inf],labels=['0','1-4','5-19','20+'])
    grouped['gap'] = loss['dynamic']-individual_loss(pred[MARKET].to_numpy(),y)
    history_rows = []
    for band,g in grouped.groupby('history_band',observed=True):
        lo,hi = interval(g.gap.to_numpy(),g.date.dt.to_period('W-SUN').astype(str).to_numpy())
        history_rows.append(dict(history_band=str(band),n=len(g),gap=g.gap.mean(),gap_low=lo,gap_high=hi,
                                 gap_sum=g.gap.sum(),share_of_total_gap=g.gap.sum()/grouped.gap.sum()))
    pd.DataFrame(history_rows).to_csv(out/'history_groups.csv',index=False)
    summary = dict(primary_model='dynamic', n_matches=len(pred), log_loss=float(main.log_loss),
        delta_market=float(main.delta_market),market_ci95=[float(main.market_low),float(main.market_high)],
        delta_previous=float(main.delta_previous),previous_ci95=[float(main.previous_low),float(main.previous_high)],
        delta_teacher=float(dt.mean()),teacher_ci95=[float(tl),float(th)],
        delta_backbone=float(main.delta_backbone),backbone_ci95=[float(main.backbone_low),float(main.backbone_high)],
        matched_closing_minus_early=float(ds.mean()),matched_source_ci95=[float(sl),float(sh)],
        market_level_reached=bool(main.market_high<=0), improvement_over_v35_established=bool(main.previous_high<0),
        current_fixture_prices_used=False, independent_confirmation=False)
    original = pd.read_csv(ROOT/'results/market_gap/predictions.csv',parse_dates=['date'])
    original = original[original.model=='logistic'][KEYS+['target']+CLASSES]
    progress = pred.merge(original,on=KEYS+['target'],validate='one_to_one')
    initial = individual_loss(progress[CLASSES].to_numpy(),encode(progress))
    current = individual_loss(progress[[f'dynamic_{c}' for c in CLASSES]].to_numpy(),encode(progress))
    market_loss = individual_loss(progress[MARKET].to_numpy(),encode(progress))
    pl,ph = interval(current-initial,progress.date.dt.to_period('W-SUN').astype(str).to_numpy())
    summary['cumulative_progress'] = dict(original_log_loss=float(initial.mean()),
        current_minus_original=float((current-initial).mean()),ci95=[float(pl),float(ph)],
        fraction_original_market_gap_closed=float(1-(current-market_loss).mean()/(initial-market_loss).mean()),
        includes_change_to_market_informed_training=True,not_new_stage_effect=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shown = rows.loc[['backbone','wide','teacher','dynamic','pure','early_policy','closing_policy']]
    fig, axes = plt.subplots(1,2,figsize=(12,4.5))
    x = shown.delta_market.to_numpy()
    axes[0].errorbar(x,range(len(shown)),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4)
    axes[0].axvline(0,color='black',lw=1);axes[0].set_yticks(range(len(shown)),shown.index)
    axes[0].set_xlabel('Outcome log loss gap to market; 95% weekly interval')
    axes[0].set_title('Same 3198 historical fixtures')
    seasons = metrics[(metrics.model=='dynamic')&metrics.scope.str.startswith('season:')]
    x = seasons.delta_previous.to_numpy()
    axes[1].errorbar(x,range(len(seasons)),xerr=[x-seasons.previous_low,seasons.previous_high-x],fmt='o',capsize=4)
    axes[1].axvline(0,color='black',lw=1);axes[1].set_yticks(range(len(seasons)),seasons.scope.str.replace('season:','',regex=False))
    axes[1].set_xlabel('Outcome log loss change vs v3.5; 95% weekly interval')
    axes[1].xaxis.set_major_locator(MaxNLocator(4))
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/dynamic_market_state.py','src/dynamic_market_experiment.py','src/dynamic_market_forecast.py',
           'src/dynamic_market_diagnostics.py','src/market_closing_history.py','src/multihorizon_experiment.py',
           'src/market_distillation.py','src/categorical_boosting.py','data/enriched_matches.csv',
           'data/market_state_history.csv','data/market_state_manifest.json',
           'results/expanded_market_teacher/features.csv','results/market_gap/predictions.csv','docs/dynamic_market_protocol.md']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
