"""Summarise minute forecasting separately from final match forecasting."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT
from import_lineups import digest


def main():
    out=ROOT/'results/aligned_exposure';metrics=pd.read_csv(out/'metrics.csv');all_=metrics[metrics.scope=='all'].set_index('model');r=all_.loc['projection']
    coverage=pd.read_csv(out/'coverage.csv',parse_dates=['date']);weights=coverage.n_candidates.to_numpy();settings=json.loads((out/'selection.json').read_text())
    first_stage={name:float(np.average(coverage[f'{name}_mse'],weights=weights)) for name in ['minute_average','history','availability']}
    first_stage['relative_mse_reduction_availability_vs_history']=1-first_stage['availability']/first_stage['history']
    first_stage['relative_mse_reduction_vs_rolling_average']=1-first_stage['availability']/first_stage['minute_average']
    summary=dict(n_matches=3198,log_loss=float(r.log_loss),previous_log_loss=float(all_.loc['v10'].log_loss),market_log_loss=float(all_.loc['market'].log_loss),
        delta_v10=float(r.delta_v10),v10_ci95=[float(r.v10_low),float(r.v10_high)],delta_market=float(r.delta_market),market_ci95=[float(r.market_low),float(r.market_high)],
        delta_no_availability=float(r.delta_no_availability),no_availability_ci95=[float(r.no_availability_low),float(r.no_availability_high)],
        market_level_reached=bool(r.market_high<=0),improvement_over_v10_established=bool(r.v10_high<0),
        matched_status_feature_contribution_established=bool(r.no_availability_high<0),first_stage=first_stage,
        n_candidate_forecasts=int(weights.sum()),n_club_fixture_minute_audits=len(coverage),candidate_metrics_exclude_unseen_new_players=True,
        source_manifest='data/availability_manifest.json',current_status_used=False,current_XI_or_minutes_used=False,
        historical_publication_timestamp_verified=False,independent_confirmation=False,
        matched_control_uses_shared_lagged_membership=True,selection_by_season={s['season']:s['selection'] for s in settings},n_projection_fits=len(pd.read_csv(out/'projection_fits.csv')),n_rating_fits=len(pd.read_csv(out/'fits.csv')),price_training_exposures_are_prequential=True,improvement_interval_is_unadjusted_retrospective=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shown=all_.loc[['v10','projection','no_availability']];x=shown.delta_market.to_numpy()
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained',gridspec_kw={'width_ratios':[1.6,1]})
    axes[0].errorbar(x,np.arange(3),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4);axes[0].axvline(0,color='black',lw=1)
    axes[0].set_yticks(np.arange(3),['v10 reference','v11.1 aligned exposure','Matched status-free features']);axes[0].set_xlabel('Log loss minus market; weekly 95% interval')
    labels=['Rolling mean','Learned usage','Usage + past status'];values=[first_stage[n] for n in ['minute_average','history','availability']]
    axes[1].bar(labels,values,color=['#999999','#4c78a8','#59a14f']);axes[1].tick_params(axis='x',rotation=25);axes[1].set_ylabel('Minute-share MSE')
    fig.suptitle('Better minute forecasts need not improve match probabilities');fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/import_availability.py','src/availability_projection.py','src/availability_projection_experiment.py','src/availability_projection_forecast.py',
           'src/availability_projection_diagnostics.py','src/aligned_exposure_experiment.py','src/aligned_exposure_forecast.py','src/aligned_exposure_diagnostics.py','tests/test_availability_projection.py','tests/test_aligned_exposure.py','docs/aligned_exposure_protocol.md',
           'data/availability_manifest.json','data/availability_audit.csv','results/player_market/predictions.csv','results/player_market/validation_predictions.csv']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
