"""Report structural adaptation separately from ordinary extra diffusion."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT
from import_lineups import digest


def main():
    out=ROOT/'results/jump_goal';metrics=pd.read_csv(out/'metrics.csv');all_=metrics[metrics.scope=='all'].set_index('model');r=all_.loc['jump']
    settings=json.loads((out/'selection.json').read_text());audit=pd.read_csv(out/'numerical_audit.csv');jobs=pd.read_csv(out/'cache_audit.csv')
    summary=dict(n_matches=3198,log_loss=float(r.log_loss),previous_log_loss=float(all_.loc['v12'].log_loss),market_log_loss=float(all_.loc['market'].log_loss),
        delta_v12=float(r.delta_v12),v12_ci95=[float(r.v12_low),float(r.v12_high)],delta_market=float(r.delta_market),market_ci95=[float(r.market_low),float(r.market_high)],
        delta_diffuse_control=float(r.delta_diffuse_control),diffuse_control_ci95=[float(r.diffuse_control_low),float(r.diffuse_control_high)],
        market_level_reached=bool(r.market_high<=0),improvement_over_v12_established=bool(r.v12_high<0),mixture_effect_established=bool(r.diffuse_control_high<0),
        selection_by_season={s['season']:s['selection'] for s in settings},selected_mixture_seasons=[s['season'] for s in settings if s['selection']['family']=='mixture'],
        selected_diffuse_seasons=[s['season'] for s in settings if s['selection']['family']=='diffuse'],
        min_covariance_eigenvalue=float(audit.covariance_min_eigenvalue.min()),max_map_residual=float(audit.max_map_residual.max()),
        n_numerical_audits=len(audit),n_adaptive_control_histories=len(jobs),identity_replay_n_matches_per_fold=6396,
        sum_filter_elapsed_seconds_from_cache_origins=float(jobs.elapsed_seconds.sum()),
        current_fixture_prices_XI_goals_xg_used=False,independent_confirmation=False,confidence_intervals_unadjusted_for_entire_search=True,
        jump_probability_is_model_conditional_country_day_not_verified_team_event=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained');shown=all_.loc[['v12','jump','diffuse_control']];x=shown.delta_market.to_numpy()
    axes[0].errorbar(x,np.arange(3),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4);axes[0].axvline(0,color='black',lw=1)
    axes[0].set_yticks(np.arange(3),['v12 reference','v13 selected family','Matched diffuse control']);axes[0].set_xlabel('Log loss minus market; weekly 95% interval')
    seasons=metrics[(metrics.model=='jump')&metrics.scope.str.startswith('season:')];x=seasons.delta_v12.to_numpy()
    axes[1].errorbar(x,np.arange(len(seasons)),xerr=[x-seasons.v12_low,seasons.v12_high-x],fmt='o',capsize=4);axes[1].axvline(0,color='black',lw=1)
    axes[1].set_yticks(np.arange(len(seasons)),seasons.scope.str.replace('season:','',regex=False));axes[1].set_xlabel('Log loss minus v12; weekly 95% interval')
    fig.suptitle('Smooth diffusion versus occasional jumps; same 3,198 historical fixtures');fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/jump_goal_state.py','src/jump_goal_experiment.py','src/jump_goal_forecast.py','src/jump_goal_diagnostics.py','tests/test_jump_goal.py','docs/jump_goal_protocol.md',
           'src/division_market_state.py','src/context_goal_state.py','src/joint_goal_state.py','src/dynamic_market_state.py','data/division_market_matches.csv',
           'results/transfer_shock/predictions.csv','results/transfer_shock/validation_predictions.csv','results/division_bridge/selection.json']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
