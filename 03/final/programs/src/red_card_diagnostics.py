"""Create the recorded-card coverage summary and paired comparison chart."""
import json
import pandas as pd
from experiment import ROOT


def main():
    out=ROOT/'results/red_card_history'
    a=pd.read_csv(out/'card_audit.csv')
    result=dict(n_history_matches=len(a),n_observed=int(a.card_observed.sum()),
        n_unknown=int((~a.card_observed).sum()),n_recorded_red_matches=int((a.card_observed & a.recorded_red_cards.gt(0)).sum()),
        n_clean_xg_updates=int(a.xg_update_allowed.sum()),no_test_matches_removed=True,market_level_achieved=False)
    (out/'coverage_summary.json').write_text(json.dumps(result,indent=2)+'\n')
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
