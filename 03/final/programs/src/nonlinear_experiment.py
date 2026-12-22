"""Controlled family comparison, source-only tuning and temporal evaluation."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.inspection import permutation_importance
from experiment import ROOT,FEATURES,CLASSES
from transfer_experiment import new_classifier,CONFIG
from multileague_service import league_features
from advanced_experiment import probabilities,reliability
from draw_experiment import evaluate,decisions

GRIDS={'logistic':[{'C':c} for c in [.1,1.,10.]],
       'boosting':[{'max_leaf_nodes':leaves,'l2_regularization':l2} for leaves in [3,7] for l2 in [1.,10.]],
       'forest':[{'max_depth':depth,'min_samples_leaf':leaf} for depth in [3,6] for leaf in [10,30]]}

def build(family,params):
    if family=='logistic':return new_classifier(params['C'])
    if family=='boosting':return HistGradientBoostingClassifier(max_iter=150,learning_rate=.05,min_samples_leaf=30,early_stopping=False,random_state=42,**params)
    if family=='forest':return RandomForestClassifier(n_estimators=150,max_features=1.,random_state=42,n_jobs=1,**params)
    raise ValueError('Unknown family')

def compare(pred):
    rows=[]
    rng=np.random.default_rng(42)
    keys=['season','date','home','away','target']
    for (league,training),g in pred.groupby(['league','training']):
        reference=g[g.family=='logistic'].set_index(keys).sort_index()
        y=np.array([CLASSES.index(c) for c in reference.index.get_level_values('target')])
        weeks=pd.to_datetime(reference.index.get_level_values('date')).to_period('W').astype(str)
        blocks=[np.flatnonzero(weeks==w) for w in sorted(set(weeks))]
        for family in ['boosting','forest']:
            candidate=g[g.family==family].set_index(keys).reindex(reference.index)
            assert not candidate[CLASSES].isna().any().any()
            delta=np.log(np.clip(reference[CLASSES].to_numpy()[np.arange(len(y)),y],1e-15,1))-np.log(np.clip(candidate[CLASSES].to_numpy()[np.arange(len(y)),y],1e-15,1))
            samples=[delta[np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])].mean() for _ in range(2000)]
            low,high=np.quantile(samples,[.025,.975])
            adjusted_low,adjusted_high=np.quantile(samples,[.05/24,1-.05/24])
            rows.append({'league':league,'training':training,'family':family,'reference':'logistic','delta_log_loss':delta.mean(),'ci95_low':low,'ci95_high':high,'bonferroni_low':adjusted_low,'bonferroni_high':adjusted_high})
    return pd.DataFrame(rows)

def main():
    out=ROOT/'results/nonlinear'
    out.mkdir(parents=True,exist_ok=True)
    source=league_features('epl')
    scores,predictions,tuning,selections,splits,importance=[],[],[],[],[],[]
    for season in CONFIG['test_seasons']:
        previous=sorted(source.season.unique())[sorted(source.season.unique()).index(season)-1]
        fit=source[source.season<previous]
        val=source[source.season==previous]
        assert fit.date.max()<val.date.min()
        for family,grid in GRIDS.items():
            candidates=[]
            for index,params in enumerate(grid):
                model=build(family,params).fit(fit[FEATURES],fit.target)
                loss=log_loss(val.target,probabilities(model,val[FEATURES]),labels=CLASSES)
                candidates.append((loss,index,model,params))
                tuning.append({'test_season':season,'validation_season':previous,'family':family,'candidate':index,'params':json.dumps(params,sort_keys=True),'validation_log_loss':loss})
            loss,index,frozen,params=min(candidates,key=lambda x:(x[0],x[1]))
            selections.append({'test_season':season,'validation_season':previous,'family':family,'params':json.dumps(params,sort_keys=True),'validation_log_loss':loss,'fit_max_date':str(fit.date.max().date()),'validation_min_date':str(val.date.min().date()),'validation_max_date':str(val.date.max().date())})
            perm=permutation_importance(frozen,val[FEATURES],val.target,scoring='neg_log_loss',n_repeats=5,random_state=42,n_jobs=1)
            for feature,mean,std in zip(FEATURES,perm.importances_mean,perm.importances_std):
                importance.append({'test_season':season,'family':family,'feature':feature,'mean_loss_increase':mean,'std_repeats':std,'scope':'English validation, before refit'})
            source_train=source[source.season<season]
            source_model=build(family,params).fit(source_train[FEATURES],source_train.target)
            for league in ['bundesliga','laliga']:
                data=league_features(league)
                local=data[data.season<season]
                test=data[data.season==season]
                assert max(source_train.date.max(),local.date.max())<test.date.min()
                splits.append({'league':league,'season':season,'family':family,'source_train_max_date':str(source_train.date.max().date()),'local_train_max_date':str(local.date.max().date()),'test_min_date':str(test.date.min().date()),'n_source':len(source_train),'n_local':len(local),'n_test':len(test)})
                for training,train in [('transfer',source_train),('local',local),('pooled',pd.concat([source_train,local],ignore_index=True))]:
                    model=source_model if training=='transfer' else build(family,params).fit(train[FEATURES],train.target)
                    p=probabilities(model,test[FEATURES])
                    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
                    _,ece=reliability(test.target,p)
                    scores.append({'league':league,'season':season,'family':family,'training':training,'n_train':len(train),'n_test':len(test),'ece_macro':ece,**evaluate(test.target,p,decisions(p))})
                    frame=test[['season','date','home','away','target']].copy()
                    frame['date']=frame.date.dt.strftime('%Y-%m-%d')
                    frame=frame.assign(league=league,family=family,training=training)
                    frame[CLASSES]=p
                    predictions.append(frame)
            print(f'{season} {family} completed',flush=True)
    score=pd.DataFrame(scores)
    pred=pd.concat(predictions,ignore_index=True)
    summary=score.groupby(['league','training','family']).mean(numeric_only=True).reset_index()
    comparisons=compare(pred)
    for name,frame in [('metrics',score),('predictions',pred),('summary',summary),('tuning',pd.DataFrame(tuning)),('selections',pd.DataFrame(selections)),('splits',pd.DataFrame(splits)),('importance',pd.DataFrame(importance)),('comparisons',comparisons)]:frame.to_csv(out/(name+'.csv'),index=False)
    from model_registry import provenance
    metadata={'protocol':'0.7','run_date':'2026-10-11','grid':GRIDS,'seed':42,'bootstrap_repeats':2000,'evaluations':len(score),'tuning_evaluations':len(tuning),'prediction_rows':len(pred),'features':FEATURES,'provenance':provenance(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ROOT/'docs/nonlinear_protocol.md').read_bytes()).hexdigest(),'limitations':['Previously inspected target seasons.','Source-selected parameters reused for local and pooled fits.','Bootstrap intervals approximate and do not capture all temporal dependence.','Permutation importance is not causal and correlated features can mask importance.']}
    (out/'run.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,league in zip(axes,['bundesliga','laliga']):
        table=summary[summary.league==league].pivot(index='training',columns='family',values='log_loss')
        table.plot.bar(ax=ax,rot=0)
        ax.set_title(league)
        ax.set_ylabel('Mean seasonal log loss (lower is better)')
        ax.set_ylim(.9,1.15)
    fig.tight_layout()
    fig.savefig(out/'family_comparison.png',dpi=160)
    print(summary[['league','training','family','log_loss','accuracy','macro_f1']].to_string(index=False))
    print(comparisons.to_string(index=False))

if __name__=='__main__':main()
