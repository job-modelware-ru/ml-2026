"""Summarise the fixed division-history experiment without promoting sensitivities."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT
from import_lineups import digest


def main():
    out=ROOT/'results/division_bridge';metrics=pd.read_csv(out/'metrics.csv');all_=metrics[metrics.scope=='all'].set_index('model')
    pred=pd.read_csv(out/'predictions.csv');row=all_.loc['bridge'];manifest=json.loads((ROOT/'data/division_market_manifest.json').read_text())
    settings=json.loads((out/'selection.json').read_text())
    summary=dict(n_matches=len(pred),n_history=manifest['n_rows'],n_new_history=manifest['n_new_rows'],
        log_loss=float(row.log_loss),previous_log_loss=float(all_.loc['v8'].log_loss),market_log_loss=float(all_.loc['market'].log_loss),
        delta_market=float(row.delta_market),market_ci95=[float(row.market_low),float(row.market_high)],
        delta_v8=float(row.delta_v8),v8_ci95=[float(row.v8_low),float(row.v8_high)],
        delta_no_lower_control=float(row.delta_no_lower_control),no_lower_control_ci95=[float(row.no_lower_control_low),float(row.no_lower_control_high)],
        market_level_reached=bool(row.market_high<=0),improvement_over_v8_established=bool(row.v8_high<0),
        transition_matches=int(pred.transfer_gate.sum()),cold_start_matches=int(pred.cold_start.sum()),
        selection_by_season={s['season']:s['selection'] for s in settings},
        current_fixture_observations_used=False,independent_confirmation=False,
        no_lower_comparison_is_observations_plus_prior=True,diagnostic_sensitivities_are_not_primary=True)
    for group in ['transition','established','cold_start']:
        r=metrics[(metrics.scope==group)&(metrics.model=='bridge')].iloc[0]
        summary[group]=dict(n=int(r.n),log_loss=float(r.log_loss),delta_v8=float(r.delta_v8),ci95=[float(r.v8_low),float(r.v8_high)])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shown=all_.loc[['v8','bridge','no_lower_control','long_both_gap1.2']]
    fig,ax=plt.subplots(figsize=(9,3.8));x=shown.delta_market.to_numpy()
    ax.errorbar(x,np.arange(len(shown)),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4)
    ax.axvline(0,color='black',lw=1);ax.set_yticks(np.arange(len(shown)),['v8 reference','v9 selected on past','v9 matched no-lower control','Gap 1.2 all fixtures (diagnostic)'])
    ax.set_xlabel('Log loss minus market; 95% paired calendar-week interval')
    ax.set_title('35,768 history matches; same 3,198 evaluated fixtures')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/division_market_state.py','src/division_market_experiment.py','src/division_bridge_forecast.py','src/division_bridge_diagnostics.py',
        'src/import_division_market.py','tests/test_division_bridge.py','docs/division_bridge_protocol.md','data/division_market_matches.csv',
        'data/division_market_manifest.json','data/division_market_audit.csv','data/division_market_exclusions.csv','data/division_market_missing_prices.csv']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
