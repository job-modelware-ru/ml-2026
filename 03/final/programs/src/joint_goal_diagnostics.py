"""Separate the unified-model outcome result from the controlled xG effect."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from market_residual import MARKET,encode,individual_loss,interval


def main(expanded=False):
    out=ROOT/('results/joint_goal_ranges' if expanded else 'results/joint_goal_state');metrics=pd.read_csv(out/'metrics.csv')
    rows=metrics[metrics.scope=='all'].set_index('model');main_row=rows.loc['joint']
    pred=pd.read_csv(out/'predictions.csv',parse_dates=['date']);y=encode(pred)
    weeks=pred.date.dt.to_period('W-SUN').astype(str).to_numpy()
    original=pd.read_csv(ROOT/'results/market_gap/predictions.csv',parse_dates=['date'])
    original=original[original.model=='logistic'][KEYS+['target']+CLASSES]
    progress=pred.merge(original,on=KEYS+['target'],validate='one_to_one');yp=encode(progress)
    initial=individual_loss(progress[CLASSES].to_numpy(),yp)
    current=individual_loss(progress[[f'joint_{c}' for c in CLASSES]].to_numpy(),yp)
    market=individual_loss(progress[MARKET].to_numpy(),yp)
    lo,hi=interval(current-initial,progress.date.dt.to_period('W-SUN').astype(str).to_numpy())
    summary=dict(version='6.1' if expanded else '6.0',primary_model='joint',n_matches=len(pred),log_loss=float(main_row.log_loss),
        market_log_loss=float(rows.loc['market'].log_loss),delta_market=float(main_row.delta_market),
        market_ci95=[float(main_row.market_low),float(main_row.market_high)],
        delta_v5=float(main_row.delta_v5),v5_ci95=[float(main_row.v5_low),float(main_row.v5_high)],
        controlled_xg_effect=float(main_row.delta_controlled_no_xg),
        controlled_xg_ci95=[float(main_row.controlled_no_xg_low),float(main_row.controlled_no_xg_high)],
        delta_price_only_policy=float(main_row.delta_price_only),price_only_ci95=[float(main_row.price_only_low),float(main_row.price_only_high)],
        market_level_reached=bool(main_row.market_high<=0),improvement_over_v5_established=bool(main_row.v5_high<0),
        controlled_xg_improvement_established=bool(main_row.controlled_no_xg_high<0),
        current_fixture_prices_or_xg_used=False,independent_confirmation=False,
        cumulative_progress=dict(original_log_loss=float(initial.mean()),current_minus_original=float((current-initial).mean()),
            ci95=[float(lo),float(hi)],fraction_original_market_gap_closed=float(1-(current-market).mean()/(initial-market).mean()),
            not_new_stage_effect=True,includes_market_informed_training=True))
    if expanded:
        prior=pd.read_csv(ROOT/'results/joint_goal_state/predictions.csv',parse_dates=['date'])
        prior=prior[KEYS+['target']+[f'joint_{c}' for c in CLASSES]].rename(columns={f'joint_{c}':f'v60_{c}' for c in CLASSES})
        compared=pred.merge(prior,on=KEYS+['target'],validate='one_to_one');yc=encode(compared)
        delta=individual_loss(compared[[f'joint_{c}' for c in CLASSES]].to_numpy(),yc)-individual_loss(compared[[f'v60_{c}' for c in CLASSES]].to_numpy(),yc)
        low,high=interval(delta,compared.date.dt.to_period('W-SUN').astype(str).to_numpy())
        summary.update(delta_v60=float(delta.mean()),v60_ci95=[float(low),float(high)])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shown=rows.loc[['wide','v5','backbone','price_only','controlled_no_xg','pure_joint','joint']]
    fig,axes=plt.subplots(1,2,figsize=(13,4.7))
    x=shown.delta_market.to_numpy()
    axes[0].errorbar(x,range(len(shown)),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4)
    axes[0].axvline(0,color='black',lw=1);axes[0].set_yticks(range(len(shown)),shown.index)
    axes[0].set_xlabel('Outcome log loss gap to market; 95% weekly interval')
    axes[0].set_title('Same 3198 historical fixtures')
    seasons=metrics[(metrics.model=='joint')&metrics.scope.str.startswith('season:')]
    x=seasons.delta_controlled_no_xg.to_numpy()
    axes[1].errorbar(x,range(len(seasons)),xerr=[x-seasons.controlled_no_xg_low,seasons.controlled_no_xg_high-x],fmt='o',capsize=4)
    axes[1].axvline(0,color='black',lw=1);axes[1].set_yticks(range(len(seasons)),seasons.scope.str.replace('season:','',regex=False))
    axes[1].xaxis.set_major_locator(MaxNLocator(4))
    axes[1].set_xlabel('Joint minus matched no-xG; 95% weekly interval')
    axes[1].set_title('Controlled xG contribution')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    states=pd.read_csv(out/'states.csv',parse_dates=['date'])
    sample=states[(states.league=='epl')&(states.season=='2024-2025')]
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for team in ['Manchester City','Arsenal','Liverpool','Manchester Utd']:
        own=[]
        for side in ['home','away']:
            part=sample[sample[side]==team][['date',f'{side}_attack',f'{side}_vulnerability']].copy()
            part.columns=['date','attack','vulnerability'];own.append(part)
        own=pd.concat(own).sort_values('date')
        axes[0].plot(own.date,np.exp(own.attack),label=team)
        axes[1].plot(own.date,np.exp(own.vulnerability),label=team)
    for ax in axes:
        ax.axhline(1,color='black',lw=.8);ax.tick_params(axis='x',rotation=25)
    axes[0].set_title('Attack multiplier; higher means stronger attack')
    axes[1].set_title('Vulnerability multiplier; lower means stronger defence')
    axes[0].legend(fontsize=8);axes[0].set_ylabel('exp(latent team component)')
    fig.suptitle('2024/25 pre-match states; fixed season configuration, no future smoothing')
    fig.tight_layout();fig.savefig(out/'attack_defence.png',dpi=170);plt.close(fig)
    paths=['src/joint_goal_state.py','src/joint_goal_experiment.py','src/joint_goal_diagnostics.py','src/joint_goal_forecast.py',
           'src/market_implied_goals.py','src/dynamic_market_state.py','src/advanced_experiment.py',
           'data/enriched_matches.csv','data/market_implied_goals.csv','data/market_implied_goals_manifest.json',
           'results/dynamic_market/backbone_predictions.csv','results/dynamic_market/predictions.csv',
           'results/market_gap/predictions.csv','docs/joint_goal_state_protocol.md']
    if expanded:paths+=['src/joint_goal_ranges.py','docs/joint_goal_range_protocol.md','results/joint_goal_state/predictions.csv']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded',action='store_true')
    main(expanded=parser.parse_args().expanded)
