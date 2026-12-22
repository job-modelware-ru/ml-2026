"""Summarise market teaching, keeping price imitation separate from outcomes."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT, CLASSES
from market_residual import MARKET, encode, individual_loss, interval
from market_distillation import kl


def main():
    out = ROOT/'results/expanded_market_teacher'
    metrics = pd.read_csv(out/'metrics.csv'); all_rows = metrics[metrics.scope=='all'].set_index('model')
    pred = pd.read_csv(out/'predictions.csv')
    q = pred[MARKET].to_numpy(); p = pred[[f'tree_{c}' for c in CLASSES]].to_numpy()
    base = pred[[f'wide_{c}' for c in CLASSES]].to_numpy()
    teacher, old = all_rows.loc['tree'], all_rows.loc['wide']
    weeks = pd.to_datetime(pred.date).dt.to_period('W-SUN').astype(str).to_numpy()
    delta_kl = kl(q, p)-kl(q, base)
    kl_low, kl_high = interval(delta_kl, weeks)
    summary = dict(n_matches=len(pred), primary_model='tree',
        market_level_reached=bool(teacher.market_high<=0),
        improvement_over_previous_established=bool(teacher.previous_high<0),
        log_loss=float(teacher.log_loss), market_log_loss=float(all_rows.loc['market'].log_loss),
        delta_market=float(teacher.delta_market), market_ci95=[float(teacher.market_low), float(teacher.market_high)],
        delta_previous=float(teacher.delta_previous), previous_ci95=[float(teacher.previous_low), float(teacher.previous_high)],
        kl_market=float(teacher.kl_market), kl_previous=float(old.kl_market),
        fraction_kl_distance_closed=float(1-teacher.kl_market/old.kl_market),
        delta_kl=float(delta_kl.mean()), delta_kl_ci95=[float(kl_low), float(kl_high)],
        probability_rmse=float(teacher.probability_rmse), previous_rmse=float(old.probability_rmse),
        market_agreement=float(teacher.market_agreement),
        outcome_gap_decomposition=dict(expected_under_market=float(teacher.kl_market),
            realised_outcome_residual=float(teacher.delta_market-teacher.kl_market)),
        not_independent_confirmation=True, historical_market_used_for_training=True,
        current_fixture_odds_used=False)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    shown = all_rows.loc[['wide', 'tree', 'student', 'soft', 'no_memory', 'outcome']]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = shown.delta_market.to_numpy()
    axes[0].errorbar(x, range(len(shown)), xerr=[x-shown.market_low, shown.market_high-x], fmt='o', capsize=4)
    axes[0].axvline(0, color='black', lw=1); axes[0].set_yticks(range(len(shown)), shown.index)
    axes[0].set_xlabel('Outcome log loss gap to market\n95% paired weekly interval')
    axes[0].set_title('Outcome quality: lower is better')
    axes[1].barh(range(len(shown)), shown.kl_market)
    axes[1].set_yticks(range(len(shown)), shown.index)
    axes[1].set_xlabel('KL(market || model)')
    axes[1].set_title('Distance to market probabilities')
    axes[2].scatter(q.ravel(), p.ravel(), s=3, alpha=.12, rasterized=True)
    axes[2].plot([0, 1], [0, 1], color='black', lw=1)
    axes[2].set(xlabel='Market probability', ylabel='Student probability', title='All 3198 fixtures, three outcomes')
    fig.tight_layout(); fig.savefig(out/'comparison.png', dpi=170); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__=='__main__':
    main()
