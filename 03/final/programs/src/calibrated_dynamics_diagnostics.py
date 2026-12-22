"""Separate calibration of latent price uncertainty from outcome improvements."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT
from import_lineups import digest


def main():
    out=ROOT/'results/calibrated_dynamics';metrics=pd.read_csv(out/'metrics.csv');all_=metrics[metrics.scope=='all'].set_index('model');r=all_.loc['calibrated']
    settings=json.loads((out/'selection.json').read_text());curves=pd.read_csv(out/'scale_curve.csv');audit=pd.read_csv(out/'numerical_audit.csv');observer=pd.read_csv(out/'observer_audit.csv')
    g=audit[audit.family=='gaussian'];scale_summary={}
    for season,frame in curves[~curves.fallback].groupby('test_season'):
        scale_summary[season]=dict(median=float(frame.scale.median()),min=float(frame.scale.min()),max=float(frame.scale.max()),n_month_country_rows=len(frame))
    summary=dict(n_matches=3198,log_loss=float(r.log_loss),previous_log_loss=float(all_.loc['v12'].log_loss),market_log_loss=float(all_.loc['market'].log_loss),
        delta_v12=float(r.delta_v12),v12_ci95=[float(r.v12_low),float(r.v12_high)],delta_market=float(r.delta_market),market_ci95=[float(r.market_low),float(r.market_high)],
        delta_gaussian_control=float(r.delta_gaussian_control),gaussian_control_ci95=[float(r.gaussian_control_low),float(r.gaussian_control_high)],
        delta_uncalibrated_control=float(r.delta_uncalibrated_control),uncalibrated_control_ci95=[float(r.uncalibrated_control_low),float(r.uncalibrated_control_high)],
        market_level_reached=bool(r.market_high<=0),improvement_over_v12_established=bool(r.v12_high<0),
        jump_addition_established=bool(r.gaussian_control_high<0),calibration_package_established=bool(r.uncalibrated_control_high<0),
        selection_by_season={s['season']:s['selection'] for s in settings},scale_by_fold=scale_summary,
        observer_nis=observer[['test_season','league','dimension_weighted_nis']].to_dict('records'),gaussian_nis=g[['test_season','league','dimension_weighted_nis']].to_dict('records'),
        min_covariance_eigenvalue=float(audit.covariance_min_eigenvalue.min()),max_map_residual=float(audit.max_map_residual.max()),
        n_clipped_sides=int(pd.read_csv(out/'features.csv').n_clipped_sides.sum()),current_fixture_prices_XI_goals_xg_used=False,
        independent_confirmation=False,confidence_intervals_unadjusted_for_entire_search=True,
        scale_is_plugin_mle_under_frozen_observer_not_full_new_filter_mle=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained');shown=all_.loc[['v12','calibrated','gaussian_control','uncalibrated_control']];x=shown.delta_market.to_numpy()
    axes[0].errorbar(x,np.arange(4),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4);axes[0].axvline(0,color='black',lw=1)
    axes[0].set_yticks(np.arange(4),['v12 reference','v13.1 selected','Calibrated Gaussian control','Uncalibrated family control']);axes[0].set_xlabel('Log loss minus market; weekly 95% interval')
    axes[1].scatter(np.zeros(len(observer)),observer.dimension_weighted_nis,label='Frozen observer');axes[1].scatter(np.ones(len(g)),g.dimension_weighted_nis,label='Calibrated Gaussian')
    axes[1].axhline(1,color='black',lw=1);axes[1].set_yscale('log');axes[1].set_xticks([0,1],['Old observer','Calibrated Gaussian']);axes[1].set_ylabel('Normalized price innovation')
    fig.suptitle('Price covariance calibration and outcome forecasting are different tasks');fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/calibrated_dynamics.py','src/calibrated_dynamics_experiment.py','src/calibrated_dynamics_forecast.py','src/calibrated_dynamics_diagnostics.py',
        'src/jump_goal_state.py','src/jump_goal_experiment.py','tests/test_calibrated_dynamics.py','docs/calibrated_dynamics_protocol.md','data/division_market_matches.csv',
        'results/transfer_shock/predictions.csv','results/transfer_shock/validation_predictions.csv','results/division_bridge/selection.json']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
