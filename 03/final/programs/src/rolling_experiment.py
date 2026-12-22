"""Periodic retraining with strict calendar-day availability and an update ledger."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from experiment import ROOT,CLASSES,load_matches
from advanced_experiment import goal_probabilities
from draw_experiment import fit_team_model,rates,decisions,evaluate

CONFIG={'interval_days':[None,28,7],'bootstrap_repeats':2000,'seed':42}

def rolling_predict(history,fixtures,alpha,half_life,interval_days):
    model=None
    last_update=None
    predictions=[]
    ledger=[]
    for date,batch in fixtures.groupby('date',sort=True):
        if model is None or (interval_days is not None and (date-last_update).days>=interval_days):
            available=pd.concat([history,fixtures[fixtures.date<date]],ignore_index=True)
            available=available[available.date<date].sort_values('date')
            assert len(available)>0 and available.date.max()<date
            model=fit_team_model(available,alpha,half_life)
            last_update=date
            ledger.append({'forecast_date':str(date.date()),'train_max_date':str(available.date.max().date()),'n_train':len(available),'interval_days':interval_days})
        h,a=rates(model,batch)
        p=goal_probabilities(h,a)
        predictions.append(pd.DataFrame(p,index=batch.index,columns=CLASSES))
    return pd.concat(predictions).reindex(fixtures.index).to_numpy(),pd.DataFrame(ledger)

def main():
    out=ROOT/'results/rolling'
    out.mkdir(parents=True,exist_ok=True)
    df,audit=load_matches(ROOT/'data/matches.csv')
    prior=pd.read_csv(ROOT/'results/draws/selections.csv')
    baseline=pd.read_csv(ROOT/'results/draws/predictions.csv')
    metrics,predictions,tuning,updates,selections=[],[],[],[],[]
    for chosen in prior.itertuples():
        season=chosen.season
        validation=chosen.validation_season
        fit=df[df.season<validation]
        val=df[df.season==validation]
        train=df[df.season<season]
        test=df[df.season==season]
        half_life=None if pd.isna(chosen.half_life_days) else float(chosen.half_life_days)
        candidates=[]
        for interval in CONFIG['interval_days']:
            p,ledger=rolling_predict(fit,val,chosen.alpha,half_life,interval)
            loss=log_loss(val.target,p,labels=CLASSES)
            candidates.append((loss,interval))
            tuning.append({'test_season':season,'validation_season':validation,'interval_days':interval,'validation_log_loss':loss,'n_updates':len(ledger)})
            ledger['season']=season
            ledger['phase']='validation'
            updates.append(ledger)
        # Ties prefer fewer updates. No test information enters interval selection.
        _,best=min(candidates,key=lambda x:(x[0],-(x[1] if x[1] is not None else 100000)))
        selections.append({'season':season,'validation_season':validation,'interval_days':best,'alpha':chosen.alpha,'half_life_days':half_life})
        outputs={}
        for interval in CONFIG['interval_days']:
            p,ledger=rolling_predict(train,test,chosen.alpha,half_life,interval)
            name='static' if interval is None else f'update_{interval}d'
            outputs[name]=p
            if interval==best:outputs['validation_selected']=p
            ledger['season']=season
            ledger['phase']='evaluation'
            updates.append(ledger)
        ref=baseline[(baseline.season==season)&(baseline.model=='elo_reference')].set_index(['date','home','away'])
        keys=pd.MultiIndex.from_arrays([test.date.dt.strftime('%Y-%m-%d'),test.home,test.away])
        outputs['elo_reference']=ref.loc[keys,CLASSES].to_numpy()
        # Ensure static rates reproduce the preceding independent experiment.
        static=baseline[(baseline.season==season)&(baseline.model=='team_poisson_refit')].set_index(['date','home','away'])
        np.testing.assert_allclose(outputs['static'],static.loc[keys,CLASSES].to_numpy(),rtol=1e-6,atol=1e-8)
        for name,p in outputs.items():
            action=decisions(p)
            metrics.append({'season':season,'model':name,'n_test':len(test),**evaluate(test.target,p,action)})
            for row,prob,decision in zip(test.itertuples(),p,action):
                predictions.append({'season':season,'date':str(row.date.date()),'home':row.home,'away':row.away,'target':row.target,'model':name,'decision':decision,**dict(zip(CLASSES,prob))})
        print(f'{season}: selected interval {best}',flush=True)
    scores=pd.DataFrame(metrics)
    pred=pd.DataFrame(predictions)
    scores.to_csv(out/'metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False)
    scores.groupby('model').mean(numeric_only=True).to_csv(out/'summary.csv')
    pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
    pd.concat(updates,ignore_index=True).to_csv(out/'updates.csv',index=False)
    indexed={name:g.set_index(['season','date','home','away','target']).sort_index() for name,g in pred.groupby('model')}
    selected=indexed['validation_selected']
    target=np.array([CLASSES.index(y) for y in selected.index.get_level_values('target')])
    left=-np.log(selected[CLASSES].to_numpy()[np.arange(len(target)),target])
    weeks=pd.to_datetime(selected.index.get_level_values('date')).to_period('W').astype(str)
    blocks=[np.flatnonzero(weeks==w) for w in sorted(set(weeks))]
    rng=np.random.default_rng(CONFIG['seed'])
    comparisons=[]
    for name in ['static','elo_reference']:
        right=indexed[name].reindex(selected.index)[CLASSES].to_numpy()
        assert np.isfinite(right).all()
        delta=left+np.log(right[np.arange(len(target)),target])
        samples=[float(delta[np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])].mean()) for _ in range(CONFIG['bootstrap_repeats'])]
        lo,hi=np.quantile(samples,[.025,.975])
        comparisons.append({'candidate':'validation_selected','reference':name,'delta_log_loss':float(delta.mean()),'ci95_low':lo,'ci95_high':hi})
    pd.DataFrame(comparisons).to_csv(out/'comparisons.csv',index=False)
    metadata={'protocol':'0.4','config':CONFIG,'audit':audit,'data_sha256':hashlib.sha256((ROOT/'data/matches.csv').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ROOT/'docs/rolling_protocol.md').read_bytes()).hexdigest(),'limitations':['Retrospective, already viewed seasons','Model and interval choices share validation season','Periodic refitting, not online gradient update','Weekly bootstrap exploratory']}
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(scores.groupby('model')[['accuracy','macro_f1','log_loss','brier','recall_D']].mean().to_string())
    print(pd.DataFrame(comparisons).to_string(index=False))

if __name__=='__main__':main()
