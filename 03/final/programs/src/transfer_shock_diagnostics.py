"""Separate incremental outcome value from market imitation and transfer coverage."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT,CLASSES
from import_lineups import digest
from market_residual import MARKET,interval
from market_distillation import kl


def main():
    out=ROOT/'results/transfer_shock';metrics=pd.read_csv(out/'metrics.csv');all_=metrics[metrics.scope=='all'].set_index('model');r=all_.loc['transfer']
    pred=pd.read_csv(out/'predictions.csv',parse_dates=['date']);q=pred[MARKET].to_numpy();p=pred[[f'transfer_{c}' for c in CLASSES]].to_numpy();old=pred[[f'v111_{c}' for c in CLASSES]].to_numpy()
    difference=kl(q,p)-kl(q,old);lo,hi=interval(difference,pred.date.dt.to_period('W-SUN').astype(str).to_numpy())
    source=json.loads((ROOT/'data/transfer_capital_manifest.json').read_text());settings=json.loads((out/'selection.json').read_text());fits=pd.read_csv(out/'fits.csv')
    summary=dict(n_matches=len(pred),log_loss=float(r.log_loss),previous_log_loss=float(all_.loc['v111'].log_loss),market_log_loss=float(all_.loc['market'].log_loss),
        delta_v111=float(r.delta_v111),v111_ci95=[float(r.v111_low),float(r.v111_high)],delta_market=float(r.delta_market),market_ci95=[float(r.market_low),float(r.market_high)],
        delta_no_transfer=float(r.delta_no_transfer),no_transfer_ci95=[float(r.no_transfer_low),float(r.no_transfer_high)],
        improvement_over_v111_established=bool(r.v111_high<0),transfer_contribution_established=bool(r.no_transfer_high<0),market_level_reached=bool(r.market_high<=0),
        market_kl=float(r.kl_market),previous_market_kl=float(all_.loc['v111'].kl_market),delta_market_kl=float(difference.mean()),delta_market_kl_ci95=[float(lo),float(hi)],
        market_probability_rmse=float(np.sqrt(((q-p)**2).mean())),previous_market_probability_rmse=float(np.sqrt(((q-old)**2).mean())),
        n_sources=source['n_sources'],n_raw_announcements=source['n_raw'],n_accepted_announcements=source['n_accepted'],n_known_historical_values=source['n_accepted_known_values'],
        n_fits=len(fits),max_normal_equation_residual=float(fits.normal_equation_residual.max()),
        n_clipped_sides=int(pd.read_csv(out/'features.csv').n_clipped_sides.sum()),
        selection_by_season={s['season']:s['selection'] for s in settings},current_fixture_prices_XI_goals_xg_used=False,
        first_publication_or_registration_verified=False,independent_confirmation=False,confidence_intervals_unadjusted_for_entire_search=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    shown=all_.loc[['v111','transfer','no_transfer']];x=shown.delta_market.to_numpy()
    axes[0].errorbar(x,np.arange(3),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4);axes[0].axvline(0,color='black',lw=1)
    axes[0].set_yticks(np.arange(3),['v11.1 reference','v12 transfer head','Matched head without transfers']);axes[0].set_xlabel('Log loss minus market; weekly 95% interval')
    seasons=metrics[(metrics.model=='transfer')&metrics.scope.str.startswith('season:')];x=seasons.delta_v111.to_numpy()
    axes[1].errorbar(x,np.arange(len(seasons)),xerr=[x-seasons.v111_low,seasons.v111_high-x],fmt='o',capsize=4);axes[1].axvline(0,color='black',lw=1)
    axes[1].set_yticks(np.arange(len(seasons)),seasons.scope.str.replace('season:','',regex=False));axes[1].set_xlabel('Log loss minus v11.1; weekly 95% interval')
    fig.suptitle('Transfer announcements: small mean gain, mixed season results');fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/import_transfer_announcements.py','src/transfer_shock.py','src/transfer_shock_experiment.py','src/transfer_shock_forecast.py','src/transfer_shock_diagnostics.py',
           'tests/test_transfer_shock.py','docs/transfer_shock_protocol.md','data/transfer_capital_manifest.json','data/transfer_capital_events.csv','data/transfer_announcement_audit.csv',
           'results/historical_valuations/features_lag30.csv','results/aligned_exposure/predictions.csv','results/aligned_exposure/validation_predictions.csv']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
