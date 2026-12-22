"""Paired weight-learning diagnostic using the same component forecasts."""
import json
import pandas as pd
from experiment import ROOT,CLASSES
from market_residual import encode,individual_loss,interval


def main():
    out=ROOT/'results/temporal_stacking'
    p=pd.read_csv(out/'predictions.csv',parse_dates=['date']);y=encode(p)
    a=individual_loss(p[[f'stacked_{c}' for c in CLASSES]].to_numpy(),y)
    b=individual_loss(p[[f'uniform_{c}' for c in CLASSES]].to_numpy(),y)
    lo,hi=interval(a-b,p.date.dt.to_period('W-SUN').astype(str).to_numpy())
    result=dict(comparison='learned_weights_minus_uniform_same_components',n_matches=len(p),
        delta_log_loss=float((a-b).mean()),ci95_low=float(lo),ci95_high=float(hi),retrospective=True)
    (out/'weight_effect.json').write_text(json.dumps(result,indent=2)+'\n')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=pd.read_csv(out/'metrics.csv');m=m[(m.scope=='all') & (m.model!='market')]
    x=m.delta_market.to_numpy();fig,ax=plt.subplots(figsize=(9,4))
    ax.errorbar(x,range(len(m)),xerr=[x-m.market_low.to_numpy(),m.market_high.to_numpy()-x],fmt='o',capsize=4)
    ax.set_yticks(range(len(m)),m.model);ax.axvline(0,color='black',lw=1)
    ax.set_xlabel('Log loss gap to early market; 95% weekly interval')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
