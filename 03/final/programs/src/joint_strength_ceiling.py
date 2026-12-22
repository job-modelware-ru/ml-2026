"""Explicitly post-hoc grid audit, never an unbiased selected-model result."""
import json
import numpy as np
import pandas as pd
from joint_strength import CONFIGS,rolling
from advanced_experiment import temperature_scale
from enriched_features_experiment import load_enriched
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from market_gap_experiment import MARKET
from market_residual import encode,individual_loss


def main():
    out=ROOT/'results/joint_strength_ceiling';out.mkdir(parents=True,exist_ok=True)
    data=load_enriched().sort_values(['date','league','home','away']).reset_index(drop=True)
    past=pd.read_csv(ROOT/'results/joint_strength/validation_predictions.csv',parse_dates=['date'])
    previous=past[past.season.isin(['2022-2023','2023-2024'])][KEYS+['target','config_id']+CLASSES]
    frames=[previous];fits=[];cache={}
    for c in CONFIGS:
        frames.append(rolling(data,'2024-2025',c,cache,fits,'posthoc_ceiling').assign(config_id=c['id']))
        print('ceiling',c['id']+1,'/',len(CONFIGS),flush=True)
    pred=pd.concat(frames,ignore_index=True)
    assert len(pred)==3198*45 and not pred.duplicated(KEYS+['config_id']).any()
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    pred=pred.merge(control[KEYS+['target']+MARKET],on=KEYS+['target'],validate='many_to_one')
    rows=[]
    for cid,g in pred.groupby('config_id',sort=True):
        y=encode(g);market=individual_loss(g[MARKET].to_numpy(),y).mean()
        for t in [1.,.9,1.1]:
            loss=individual_loss(temperature_scale(g[CLASSES].to_numpy(),t),y).mean()
            rows.append(dict(config_id=cid,temperature=t,log_loss=loss,delta_market=loss-market,
                test_used_for_selection=True,**{k:v for k,v in CONFIGS[int(cid)].items() if k!='id'}))
    table=pd.DataFrame(rows).sort_values('log_loss',kind='stable')
    pred.to_csv(out/'all_test_predictions.csv',index=False)
    table.to_csv(out/'hindsight_grid.csv',index=False)
    pd.DataFrame(fits).to_csv(out/'additional_fits.csv',index=False)
    paths=['src/joint_strength_ceiling.py','docs/joint_strength_ceiling_protocol.md',
        'src/joint_strength.py','results/joint_strength/validation_predictions.csv','data/enriched_matches.csv']
    (out/'run.json').write_text(json.dumps(dict(run_date='2026-11-22',analysis='posthoc_grid_ceiling',
        test_used_for_selection=True,not_valid_for_confirmatory_claim=True,n_match_configurations=len(pred),
        best_hindsight=table.iloc[0].to_dict(),n_extra_fits=len(fits),sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(table.head(10).to_string(index=False))


if __name__=='__main__':main()
