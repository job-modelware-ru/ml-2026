"""Distinguish uncertainty marginalisation from output confidence calibration."""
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
    out=ROOT/'results/predictive_goal';metrics=pd.read_csv(out/'metrics.csv').query("scope=='all'").set_index('model')
    row=metrics.loc['predictive'];settings=json.loads((out/'selection.json').read_text())
    calibrated=pd.read_csv(ROOT/'results/rolling_calibration/metrics.csv').query("scope=='all'").set_index('model')
    pred=pd.read_csv(out/'predictions.csv',parse_dates=['date'])
    old=pd.read_csv(ROOT/'results/market_gap/predictions.csv',parse_dates=['date'])
    old=old[old.model=='logistic'][KEYS+['target']+CLASSES]
    progress=pred.merge(old,on=KEYS+['target'],validate='one_to_one');y=encode(progress)
    initial=individual_loss(progress[CLASSES].to_numpy(),y);now=individual_loss(progress[[f'predictive_{c}' for c in CLASSES]].to_numpy(),y)
    market=individual_loss(progress[MARKET].to_numpy(),y);lo,hi=interval(now-initial,progress.date.dt.to_period('W-SUN').astype(str).to_numpy())
    summary=dict(n_matches=len(pred),log_loss=float(row.log_loss),market_log_loss=float(metrics.loc['market'].log_loss),
        delta_market=float(row.delta_market),market_ci95=[float(row.market_low),float(row.market_high)],
        relative_log_loss_gap=float(row.delta_market/metrics.loc['market'].log_loss),delta_v7=float(row.delta_context),v7_ci95=[float(row.context_low),float(row.context_high)],
        uncertainty_scale_by_season={s['season']:s['selection']['scale'] for s in settings},
        temperature_by_season={s['season']:s['selection']['temperature'] for s in settings},
        uncertainty_contribution=float(row.delta_point_control),uncertainty_was_selected=any(s['selection']['scale']>0 for s in settings),
        classification_unchanged=bool(np.array_equal(pred[['predictive_A','predictive_D','predictive_H']].to_numpy().argmax(1),pred[['context_A','context_D','context_H']].to_numpy().argmax(1))),
        market_level_reached=bool(row.market_high<=0),improvement_over_v7_established=bool(row.context_high<0),
        rolling_head_log_loss=float(calibrated.loc['calibrated'].log_loss),rolling_head_delta_v8=float(calibrated.loc['calibrated'].delta_v8),
        rolling_head_ci95=[float(calibrated.loc['calibrated'].v8_low),float(calibrated.loc['calibrated'].v8_high)],
        current_fixture_observations_used=False,independent_confirmation=False,
        cumulative_progress=dict(original_log_loss=float(initial.mean()),current_minus_original=float((now-initial).mean()),
            ci95=[float(lo),float(hi)],fraction_original_market_gap_closed=float(1-(now-market).mean()/(initial-market).mean()),
            not_new_stage_effect=True,includes_market_informed_training=True))
    stable=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    stable=pred.merge(stable[KEYS+['target','monthly_A','monthly_D','monthly_H']],on=KEYS+['target'],validate='one_to_one')
    sy=encode(stable);sl=individual_loss(stable[['monthly_A','monthly_D','monthly_H']].to_numpy(),sy)
    nl=individual_loss(stable[['predictive_A','predictive_D','predictive_H']].to_numpy(),sy)
    l,h=interval(nl-sl,stable.date.dt.to_period('W-SUN').astype(str).to_numpy())
    summary['versus_stable_v25']=dict(stable_log_loss=float(sl.mean()),delta=float((nl-sl).mean()),ci95=[float(l),float(h)],
        retrospective=True,includes_change_of_information_set=True,not_effect_of_v8_alone=True)
    pairs=stable[KEYS+['target']].copy();pairs['stable_v25_loss']=sl;pairs['v8_loss']=nl
    pairs.to_csv(out/'stable_baseline_comparison.csv',index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shown=pd.DataFrame([dict(label='v7 context',gap=metrics.loc['context'].delta_market,lo=metrics.loc['context'].market_low,hi=metrics.loc['context'].market_high),
        dict(label='v8 selected (T=0.95)',gap=row.delta_market,lo=row.market_low,hi=row.market_high),
        dict(label='v8 point control',gap=metrics.loc['point_control'].delta_market,lo=metrics.loc['point_control'].market_low,hi=metrics.loc['point_control'].market_high),
        dict(label='v8.1 rolling calibration',gap=calibrated.loc['calibrated'].delta_market,lo=calibrated.loc['calibrated'].market_low,hi=calibrated.loc['calibrated'].market_high)])
    fig,ax=plt.subplots(figsize=(9,4));x=shown.gap.to_numpy()
    ax.errorbar(x,range(len(shown)),xerr=[x-shown.lo,shown.hi-x],fmt='o',capsize=4)
    ax.axvline(0,color='black',lw=1);ax.set_yticks(range(len(shown)),shown.label)
    ax.set_xlabel('Outcome log loss gap to market; 95% paired weekly interval')
    ax.set_title('Same 3198 historical fixtures; integration rejected on validation')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/predictive_goal.py','src/predictive_goal_experiment.py','src/predictive_goal_forecast.py','src/predictive_goal_diagnostics.py',
           'src/rolling_outcome_calibration.py','src/rolling_calibration_forecast.py','docs/predictive_goal_protocol.md','docs/rolling_calibration_protocol.md',
           'data/enriched_matches.csv','data/market_state_history.csv','results/context_goal_state/selection.json','results/context_goal_state/predictions.csv',
           'results/rolling_calibration/backbone_2020.csv','results/rolling_calibration/predictions.csv','results/market_gap/predictions.csv',
           'results/monthly_adaptation/predictions.csv']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
