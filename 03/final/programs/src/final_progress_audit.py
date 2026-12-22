"""Paired end-to-end development audit; retrospective, not a new holdout."""
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from market_residual import individual_loss,encode,interval


def main():
    out=ROOT/'results/final_progress';out.mkdir(parents=True,exist_ok=True)
    current=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    old=pd.read_csv(ROOT/'results/market_gap/predictions.csv',parse_dates=['date'])
    old=old[old.model=='logistic'][KEYS+['target']+CLASSES]
    p=current.merge(old,on=KEYS+['target'],validate='one_to_one')
    assert len(p)==3198
    y=encode(p);weeks=p.date.dt.to_period('W-SUN').astype(str).to_numpy()
    before=individual_loss(p[CLASSES].to_numpy(),y)
    after=individual_loss(p[[f'monthly_{c}' for c in CLASSES]].to_numpy(),y)
    market=individual_loss(p[[f'early_market_p_{c}' for c in CLASSES]].to_numpy(),y)
    lo,hi=interval(after-before,weeks)
    result=dict(date='2026-11-29',analysis='retrospective_end_to_end_development',n_matches=len(p),
        original_log_loss=float(before.mean()),final_log_loss=float(after.mean()),market_log_loss=float(market.mean()),
        final_minus_original=float((after-before).mean()),ci95_low=float(lo),ci95_high=float(hi),
        original_market_gap=float((before-market).mean()),remaining_market_gap=float((after-market).mean()),
        fraction_gap_closed=float(1-(after-market).mean()/(before-market).mean()),market_level_achieved=False,
        independent_confirmation=False,
        sha256={str(f):digest(ROOT/f) for f in ['results/monthly_adaptation/predictions.csv','results/market_gap/predictions.csv','src/final_progress_audit.py']})
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    table=p[KEYS+['target']].copy()
    table['original_log_loss']=before;table['final_log_loss']=after;table['market_log_loss']=market
    table.to_csv(out/'paired_losses.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    gaps=[result['original_market_gap'],result['remaining_market_gap']]
    ax.barh(['Original independent model','Final monthly model v2.5'],gaps,color=['#8d99ae','#277da1'])
    ax.axvline(0,color='black',lw=1)
    ax.set_xlabel('Log loss gap to early market (lower is better)')
    ax.set_title('49.1% of the historical gap closed; market still ahead')
    fig.tight_layout();fig.savefig(out/'progress.png',dpi=180);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
