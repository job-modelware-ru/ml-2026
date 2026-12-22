"""Audit incremental player value and retained uncertainty without changing selection."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT
from import_lineups import digest


def main():
    out=ROOT/'results/player_market';metrics=pd.read_csv(out/'metrics.csv');all_=metrics[metrics.scope=='all'].set_index('model');r=all_.loc['player']
    fits=pd.read_csv(out/'fits.csv');features=pd.read_csv(out/'features.csv');coverage=pd.read_csv(out/'coverage.csv')
    selections=json.loads((out/'selection.json').read_text());pred=pd.read_csv(out/'predictions.csv')
    old=pred[['v9_A','v9_D','v9_H']].to_numpy();new=pred[['player_A','player_D','player_H']].to_numpy()
    summary=dict(n_matches=len(pred),log_loss=float(r.log_loss),previous_log_loss=float(all_.loc['v9'].log_loss),market_log_loss=float(all_.loc['market'].log_loss),
        delta_v9=float(r.delta_v9),v9_ci95=[float(r.v9_low),float(r.v9_high)],delta_market=float(r.delta_market),market_ci95=[float(r.market_low),float(r.market_high)],
        delta_no_player=float(r.delta_no_player),no_player_ci95=[float(r.no_player_low),float(r.no_player_high)],
        market_level_reached=bool(r.market_high<=0),improvement_over_v9_established=bool(r.v9_high<0),player_contribution_established=bool(r.no_player_high<0),
        n_monthly_fits=len(fits),max_normal_equation_residual=float(fits.normal_equation_residual.max()),max_features=int(fits.n_features.max()),
        n_predictions_clipped=int(features.clipped_home.sum()+features.clipped_away.sum()),n_changed_argmax=int((new.argmax(1)!=old.argmax(1)).sum()),
        n_source_fixtures=len(coverage),n_prior_roster_missing=int((coverage.home_past_lineups.eq(0)|coverage.away_past_lineups.eq(0)).sum()),
        draw_market_gap=float(r.draw_gap),winner_market_gap=float(r.winner_gap),
        current_XI_used=False,current_prices_used=False,independent_confirmation=False,
        selections={s['season']:s['selection'] for s in selections})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    shown=all_.loc[['v9','player','no_player']];x=shown.delta_market.to_numpy()
    fig,ax=plt.subplots(figsize=(8.5,3.5));ax.errorbar(x,np.arange(3),xerr=[x-shown.market_low,shown.market_high-x],fmt='o',capsize=4)
    ax.set_yticks(np.arange(3),['v9 reference','v10 past-roster correction','Matched correction without players'])
    ax.axvline(0,color='black',lw=1);ax.set_xlabel('Log loss minus market; 95% paired calendar-week interval')
    ax.set_title('Past lineups only; same 3,198 repeatedly studied fixtures')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    paths=['src/player_market.py','src/player_market_experiment.py','src/player_market_forecast.py','src/player_market_diagnostics.py',
           'tests/test_player_market.py','docs/player_market_protocol.md','data/lineup_manifest.json','results/division_bridge/selection.json',
           'results/division_bridge/predictions.csv','results/division_bridge/validation_predictions.csv']
    (out/'provenance.json').write_text(json.dumps(dict(sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
