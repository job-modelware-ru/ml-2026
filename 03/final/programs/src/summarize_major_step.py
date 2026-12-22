"""Build the final benchmark and calibration artifacts for the major step."""
import json
import numpy as np
import pandas as pd
from experiment import ROOT,CLASSES
from market_gap_experiment import MARKET
from market_residual import encode
from import_lineups import digest


def main():
    out=ROOT/'results/major_step';out.mkdir(parents=True,exist_ok=True)
    joint=pd.read_csv(ROOT/'results/joint_strength/metrics.csv')
    roster=pd.read_csv(ROOT/'results/roster_history/metrics.csv')
    benchmark=pd.concat([joint[joint.scope=='all'],roster[(roster.scope=='all') & (roster.model=='roster')]],ignore_index=True)
    p=pd.read_csv(ROOT/'results/joint_strength/predictions.csv')
    r=pd.read_csv(ROOT/'results/roster_history/predictions.csv')
    rows=[];eces={}
    for name in benchmark.model:
        source=r if name=='roster' else p
        values=source[MARKET].to_numpy() if name=='market' else source[[f'{name}_{c}' for c in CLASSES]].to_numpy()
        conf=values.max(1);correct=values.argmax(1)==encode(source)
        bins=np.digitize(conf,np.linspace(0,1,11)[1:-1],right=True);ece=0.
        for i in range(10):
            mask=bins==i
            mean=float(conf[mask].mean()) if mask.any() else None
            freq=float(correct[mask].mean()) if mask.any() else None
            if mask.any():ece+=mask.mean()*abs(mean-freq)
            rows.append(dict(model=name,bin=i,n=int(mask.sum()),mean_probability=mean,observed_frequency=freq))
        eces[name]=ece
    benchmark['top_label_ece']=benchmark.model.map(eces)
    benchmark.to_csv(out/'benchmark.csv',index=False);pd.DataFrame(rows).to_csv(out/'calibration.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    b=benchmark[benchmark.model!='market'];x=b.delta_market.to_numpy()
    axes[0].errorbar(x,range(len(b)),xerr=[x-b.market_low.to_numpy(),b.market_high.to_numpy()-x],fmt='o',capsize=4)
    axes[0].set_yticks(range(len(b)),b.model);axes[0].axvline(0,color='black',lw=1)
    axes[0].set_xlabel('Log loss gap to early market; 95% weekly CI')
    axes[0].set_title('Full historical comparison: 3,198 matches')
    cal=pd.DataFrame(rows)
    for name in ['selected','roster','monthly','market']:
        c=cal[(cal.model==name)&(cal.n>0)]
        axes[1].plot(c.mean_probability,c.observed_frequency,marker='o',label=name)
    axes[1].plot([.3,1],[.3,1],ls='--',color='black',lw=1)
    axes[1].set_xlabel('Top predicted probability');axes[1].set_ylabel('Observed correctness')
    axes[1].set_title('Calibration (descriptive bins)');axes[1].legend()
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    ceiling=json.loads((ROOT/'results/joint_strength_ceiling/run.json').read_text())
    paths=['results/joint_strength/run.json','results/roster_history/run.json','results/joint_strength_ceiling/run.json','src/summarize_major_step.py']
    (out/'summary.json').write_text(json.dumps(dict(run_date='2026-11-22',goal_achieved=False,
        promoted_model=None,current_candidate='v2.5',joint_fits=1455,additional_posthoc_fits=ceiling['n_extra_fits'],
        roster_fits=31,hindsight_not_confirmatory=ceiling['best_hindsight'],sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')


if __name__=='__main__':main()
