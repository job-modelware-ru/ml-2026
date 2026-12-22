"""Summarize the complete categorical-boosting tournament, including failures."""
import json
import numpy as np
import pandas as pd
from experiment import ROOT
from import_lineups import digest


def main():
    out=ROOT/'results/categorical_boosting'
    metrics=pd.read_csv(out/'metrics.csv');overall=metrics[metrics.scope=='all'].set_index('model')
    tuning=pd.read_csv(out/'tuning.csv');selections=json.loads((out/'selection.json').read_text())
    primary=overall.loc['hybrid']
    result=dict(run_date='2026-11-29',primary='hybrid',primary_log_loss=float(primary.log_loss),
        primary_delta_market=float(primary.delta_market),market_ci95=[float(primary.market_low),float(primary.market_high)],
        primary_delta_previous=float(primary.delta_previous),previous_ci95=[float(primary.previous_low),float(primary.previous_high)],
        point_market_level=bool(primary.delta_market<=0),historical_market_criterion=bool(primary.market_high<=0),
        improved_previous_criterion=bool(primary.previous_high<0),n_validation_candidates=len(tuning),
        selected_iterations=[int(s['classifier']['iterations']) for s in selections],
        selected_boost_weights=[float(s['mixture']['boost_weight']) for s in selections],
        sha256={name:digest(out/name) for name in ['metrics.csv','tuning.csv','selection.json','predictions.csv']})
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fig_data=metrics[(metrics.scope=='all')&(metrics.model!='market')]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));x=fig_data.delta_market.to_numpy()
    axes[0].errorbar(x,range(len(fig_data)),xerr=[x-fig_data.market_low.to_numpy(),fig_data.market_high.to_numpy()-x],fmt='o',capsize=4)
    axes[0].set_yticks(range(len(fig_data)),fig_data.model);axes[0].axvline(0,color='black',lw=1)
    axes[0].set_xlabel('Log loss gap to early market; 95% weekly CI')
    axes[0].set_title('Independent models on all 3,198 matches')
    curves=pd.read_csv(out/'validation_curves.csv')
    for s in selections:
        selected=tuning[(tuning.season==s['season'])&tuning.selected].iloc[0]
        curve=curves[(curves.season==s['season'])&(curves.candidate==selected.candidate)]
        axes[1].plot(curve.iteration,curve.validation_log_loss,label=s['season'])
    axes[1].set_xlabel('Tree iteration');axes[1].set_ylabel('Past validation log loss')
    axes[1].set_title('Stopping chosen before test');axes[1].legend()
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
