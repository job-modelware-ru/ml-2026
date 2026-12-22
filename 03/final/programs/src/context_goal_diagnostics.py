"""Outcome summary for contextual states and the separately tested pool."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from market_residual import MARKET,encode,individual_loss,interval


def main():
    out=ROOT/'results/context_goal_state';metrics=pd.read_csv(out/'metrics.csv')
    rows=metrics[metrics.scope=='all'].set_index('model');main=rows.loc['context']
    pool=pd.read_csv(ROOT/'results/market_opinion_pool/metrics.csv').query("scope=='all'").set_index('model')
    pred=pd.read_csv(out/'predictions.csv',parse_dates=['date'])
    old=pd.read_csv(ROOT/'results/market_gap/predictions.csv',parse_dates=['date'])
    old=old[old.model=='logistic'][KEYS+['target']+CLASSES]
    joined=pred.merge(old,on=KEYS+['target'],validate='one_to_one');y=encode(joined)
    initial=individual_loss(joined[CLASSES].to_numpy(),y)
    current=individual_loss(joined[[f'context_{c}' for c in CLASSES]].to_numpy(),y)
    market=individual_loss(joined[MARKET].to_numpy(),y)
    low,high=interval(current-initial,joined.date.dt.to_period('W-SUN').astype(str).to_numpy())
    summary=dict(n_matches=len(pred),context_log_loss=float(main.log_loss),market_log_loss=float(rows.loc['market'].log_loss),
        delta_market=float(main.delta_market),market_ci95=[float(main.market_low),float(main.market_high)],
        relative_log_loss_gap=float(main.delta_market/rows.loc['market'].log_loss),delta_v6=float(main.delta_v6),v6_ci95=[float(main.v6_low),float(main.v6_high)],
        market_level_reached=bool(main.market_high<=0),context_improvement_established=bool(main.v6_high<0),
        pool_log_loss=float(pool.loc['ensemble'].log_loss),pool_delta_v6=float(pool.loc['ensemble'].delta_joint),
        pool_ci95=[float(pool.loc['ensemble'].joint_low),float(pool.loc['ensemble'].joint_high)],
        uniform_diagnostic_log_loss=float(pool.loc['uniform'].log_loss),uniform_not_promoted_posthoc=True,
        current_fixture_prices_used=False,independent_confirmation=False,
        cumulative_progress=dict(original_log_loss=float(initial.mean()),current_minus_original=float((current-initial).mean()),
            ci95=[float(low),float(high)],fraction_original_market_gap_closed=float(1-(current-market).mean()/(initial-market).mean()),
            not_new_stage_effect=True,includes_market_informed_training=True))
    for name in ['conversion','venue','goals']:
        label=f'controlled_no_{name}'
        summary[f'controlled_{name}_effect']=dict(delta=float(main[f'delta_{label}']),ci95=[float(main[f'{label}_low']),float(main[f'{label}_high'])])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shown=pd.DataFrame([
        dict(label='v6.1',gap=rows.loc['v6'].delta_market,lo=rows.loc['v6'].market_low,hi=rows.loc['v6'].market_high),
        dict(label='context v7.0',gap=main.delta_market,lo=main.market_low,hi=main.market_high),
        dict(label='no conversion',gap=rows.loc['controlled_no_conversion'].delta_market,lo=rows.loc['controlled_no_conversion'].market_low,hi=rows.loc['controlled_no_conversion'].market_high),
        dict(label='learned pool v7.1',gap=pool.loc['ensemble'].delta_market,lo=pool.loc['ensemble'].market_low,hi=pool.loc['ensemble'].market_high),
        dict(label='uniform diagnostic',gap=pool.loc['uniform'].delta_market,lo=pool.loc['uniform'].market_low,hi=pool.loc['uniform'].market_high)])
    fig,ax=plt.subplots(figsize=(9,4));x=shown.gap.to_numpy()
    ax.errorbar(x,range(len(shown)),xerr=[x-shown.lo,shown.hi-x],fmt='o',capsize=4)
    ax.axvline(0,color='black',lw=1);ax.set_yticks(range(len(shown)),shown.label)
    ax.set_xlabel('Outcome log loss gap to market; 95% paired weekly interval')
    ax.set_title('Same 3198 historical fixtures; market remains ahead')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/context_goal_state.py','src/context_goal_experiment.py','src/context_goal_forecast.py','src/context_goal_diagnostics.py',
           'src/market_opinion_pool.py','src/market_pool_forecast.py','docs/context_goal_protocol.md','docs/market_opinion_pool_protocol.md',
           'data/enriched_matches.csv','data/market_implied_goals.csv','results/joint_goal_ranges/predictions.csv',
           'results/market_gap/predictions.csv','results/market_opinion_pool/predictions.csv']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
