"""Pre-registered cross-league evaluation with source-only parameter selection."""
from pathlib import Path
import json
import hashlib
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,f1_score
from experiment import ROOT,CLASSES,FEATURES,load_matches,make_features
from advanced_experiment import probabilities
from draw_experiment import decisions,select_draw_weight,evaluate

CONFIG={'C_grid':[.1,1.,10.],'draw_weight_grid':[1.,1.25,1.5,1.75,2.,2.5],'test_seasons':['2022-2023','2023-2024','2024-2025'],'groups':{'elo':['elo_diff'],'form':FEATURES},'seed':42,'bootstrap_repeats':2000}

def new_classifier(c):
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000))

def target_data(path):
    raw=pd.read_csv(path,parse_dates=['date'])
    assert not raw.duplicated(['league','season','home','away']).any()
    assert raw[['date','home','away','home_goals','away_goals']].notna().all().all()
    raw['target']=np.where(raw.home_goals>raw.away_goals,'H',np.where(raw.home_goals==raw.away_goals,'D','A'))
    return {league:make_features(g.sort_values(['date','home','away']).reset_index(drop=True)) for league,g in raw.groupby('league')}

def pair_comparisons(pred):
    rows=[]
    rng=np.random.default_rng(CONFIG['seed'])
    for league,g in pred.groupby('league'):
        indexed={name:part.set_index(['season','date','home','away','target']).sort_index() for name,part in g.groupby('model')}
        reference=indexed['transfer_elo']
        y=reference.index.get_level_values('target').to_numpy()
        yi=np.array([CLASSES.index(t) for t in y])
        weeks=pd.to_datetime(reference.index.get_level_values('date')).to_period('W').astype(str)
        blocks=[np.flatnonzero(weeks==w) for w in sorted(set(weeks))]
        for candidate,baseline in [('local_elo','transfer_elo'),('pooled_elo','transfer_elo'),('local_form','transfer_form'),('pooled_form','transfer_form'),('transfer_form_draw_weight','transfer_form')]:
            left=indexed[candidate].reindex(reference.index)
            right=indexed[baseline].reindex(reference.index)
            assert not left.isna().any().any() and not right.isna().any().any()
            delta=-np.log(left[CLASSES].to_numpy()[np.arange(len(y)),yi])+np.log(right[CLASSES].to_numpy()[np.arange(len(y)),yi])
            actions_left,actions_right=left.decision.to_numpy(),right.decision.to_numpy()
            losses,f1s=[],[]
            for _ in range(CONFIG['bootstrap_repeats']):
                idx=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])
                losses.append(float(delta[idx].mean()))
                if candidate=='transfer_form_draw_weight':
                    f1s.append(f1_score(y[idx],actions_left[idx],labels=CLASSES,average='macro',zero_division=0)-f1_score(y[idx],actions_right[idx],labels=CLASSES,average='macro',zero_division=0))
            lo,hi=np.quantile(losses,[.025,.975])
            rows.append({'league':league,'candidate':candidate,'reference':baseline,'metric':'log_loss','delta':float(delta.mean()),'ci95_low':lo,'ci95_high':hi})
            if f1s:
                lo,hi=np.quantile(f1s,[.025,.975])
                rows.append({'league':league,'candidate':candidate,'reference':baseline,'metric':'macro_f1','delta':float(f1_score(y,actions_left,labels=CLASSES,average='macro',zero_division=0)-f1_score(y,actions_right,labels=CLASSES,average='macro',zero_division=0)),'ci95_low':lo,'ci95_high':hi})
    return pd.DataFrame(rows)

def main():
    out=ROOT/'results/transfer'
    out.mkdir(parents=True,exist_ok=True)
    source,_=load_matches(ROOT/'data/matches.csv')
    source['season']=source.season.str.replace('epl_','',regex=False)
    source=make_features(source)
    targets=target_data(ROOT/'data/league_matches.csv')
    scores,predictions,tuning,selections,splits=[],[],[],[],[]
    for season in CONFIG['test_seasons']:
        previous=sorted(source.season.unique())[sorted(source.season.unique()).index(season)-1]
        fit=source[source.season<previous]
        val=source[source.season==previous]
        source_train=source[source.season<season]
        assert fit.date.max()<val.date.min()
        source_models={}
        for group,columns in CONFIG['groups'].items():
            candidates=[]
            for c in CONFIG['C_grid']:
                model=new_classifier(c)
                model.fit(fit[columns],fit.target)
                loss=log_loss(val.target,probabilities(model,val[columns]),labels=CLASSES)
                tuning.append({'test_season':season,'source_validation_season':previous,'group':group,'C':c,'validation_log_loss':loss})
                candidates.append((loss,c,model))
            _,c,frozen=min(candidates,key=lambda x:(x[0],x[1]))
            weight=select_draw_weight(val.target,probabilities(frozen,val[columns])) if group=='form' else 1.
            selected=new_classifier(c)
            selected.fit(source_train[columns],source_train.target)
            source_models[group]=(selected,c,weight)
            selections.append({'test_season':season,'source_validation_season':previous,'group':group,'C':c,'draw_weight':weight,'source_fit_max_date':str(fit.date.max().date()),'source_validation_min_date':str(val.date.min().date()),'source_validation_max_date':str(val.date.max().date()),'source_refit_max_date':str(source_train.date.max().date())})
        for league,data in targets.items():
            local_train=data[data.season<season]
            test=data[data.season==season]
            pooled=pd.concat([source_train,local_train],ignore_index=True)
            assert source_train.date.max()<test.date.min() and local_train.date.max()<test.date.min()
            splits.append({'league':league,'season':season,'n_source_train':len(source_train),'n_local_train':len(local_train),'n_test':len(test),'source_train_max_date':str(source_train.date.max().date()),'local_train_max_date':str(local_train.date.max().date()),'test_min_date':str(test.date.min().date()),'test_max_date':str(test.date.max().date())})
            outputs={}
            for label,train in [('source_frequency',source_train),('local_frequency',local_train)]:
                outputs[label]=(np.tile([(train.target==c).mean() for c in CLASSES],(len(test),1)),1.)
            for group,columns in CONFIG['groups'].items():
                selected,c,weight=source_models[group]
                p=probabilities(selected,test[columns])
                outputs[f'transfer_{group}']=(p,1.)
                if group=='form':outputs['transfer_form_draw_weight']=(p,weight)
                for label,train in [('local',local_train),('pooled',pooled)]:
                    model=new_classifier(c)
                    model.fit(train[columns],train.target)
                    outputs[f'{label}_{group}']=(probabilities(model,test[columns]),1.)
            for name,(p,weight) in outputs.items():
                assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1)
                action=decisions(p,weight)
                scores.append({'league':league,'season':season,'model':name,'n_test':len(test),**evaluate(test.target,p,action)})
                for r,prob,choice in zip(test.itertuples(),p,action):
                    predictions.append({'league':league,'season':season,'date':str(r.date.date()),'home':r.home,'away':r.away,'target':r.target,'model':name,'decision':choice,**dict(zip(CLASSES,map(float,prob)))})
            print(f'{league} {season}: {len(test)} fixtures',flush=True)
    score=pd.DataFrame(scores)
    pred=pd.DataFrame(predictions)
    score.to_csv(out/'metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False)
    summary=score.groupby(['league','model']).mean(numeric_only=True).reset_index()
    summary.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
    pd.DataFrame(splits).to_csv(out/'splits.csv',index=False)
    comparisons=pair_comparisons(pred)
    comparisons.to_csv(out/'comparisons.csv',index=False)
    manifest=json.loads((ROOT/'data/league_manifest.json').read_text(encoding='utf-8'))
    metadata={'protocol_version':'0.5','run_date':'2026-10-11','config':CONFIG,'data_sha256':manifest['normalized_sha256'],'source_data_sha256':hashlib.sha256((ROOT/'data/matches.csv').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ROOT/'docs/transfer_protocol.md').read_bytes()).hexdigest(),'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'evaluation_fixtures':int(score[score.model=='transfer_elo'].n_test.sum()),'prediction_rows':len(pred),'evaluations':len(score),'limitations':['Cross-league transfer requires historical target outcomes to calculate Elo/form.','Local variants use source-selected C, not target-tuned C.','Parameter and decision-weight selection share source validation.','Target seasons become explored after this evaluation.','Weekly bootstrap exploratory; no multiple comparison correction.']}
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,(league,g) in zip(axes,score.groupby('league')):
        for name in ['transfer_elo','local_elo','pooled_elo','transfer_form']:
            s=g[g.model==name]
            ax.plot(s.season,s.log_loss,'o-',label=name)
        ax.set_title(league)
        ax.set_ylabel('Log loss (lower is better)')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'league_comparison.png',dpi=160)
    print(summary[['league','model','accuracy','log_loss','macro_f1','recall_D']].to_string(index=False))
    print(comparisons.to_string(index=False))

if __name__=='__main__':main()
