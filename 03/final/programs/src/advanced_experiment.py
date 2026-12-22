"""Nested chronological validation, goal modelling, ablations and calibration."""
import json
import hashlib
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize_scalar
from scipy.stats import skellam
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, recall_score
from experiment import ROOT, CLASSES, FEATURES, load_matches, make_features, metrics

GROUPS = {'elo':['elo_diff'], 'form_only':FEATURES[1:], 'elo_points':['elo_diff','points_diff','history_min'], 'elo_goals':['elo_diff','goals_for_diff','goals_against_diff','history_min'], 'elo_form':FEATURES}
CONFIG = {'C_grid':[0.1,1.0,10.0], 'poisson_alpha_grid':[0.1,1.0,10.0], 'temperature_bounds':[0.25,4.0], 'seed':42, 'bootstrap_repeats':2000, 'calibration_bins':10}

def probabilities(model, x):
    return model.predict_proba(x)[:,[list(model.classes_).index(c) for c in CLASSES]]

def temperature_scale(p, t):
    logits = np.log(np.clip(p,1e-15,1))/t
    logits -= logits.max(axis=1,keepdims=True)
    out = np.exp(logits)
    return out/out.sum(axis=1,keepdims=True)

def goal_probabilities(home_rate, away_rate):
    h, a = np.maximum(home_rate,1e-8), np.maximum(away_rate,1e-8)
    # Independent Poisson goals imply a Skellam goal difference. No score truncation.
    p = np.column_stack([skellam.cdf(-1,h,a),skellam.pmf(0,h,a),skellam.sf(0,h,a)])
    return p/p.sum(axis=1,keepdims=True)

def poisson_fit(train, columns, alpha):
    models = []
    for target in ['home_goals','away_goals']:
        m = make_pipeline(StandardScaler(),PoissonRegressor(alpha=alpha,max_iter=2000))
        m.fit(train[columns],train[target])
        models.append(m)
    return models

def poisson_predict(models, x):
    return goal_probabilities(models[0].predict(x),models[1].predict(x))

def reliability(y, p, bins=10):
    rows=[]
    for i,c in enumerate(CLASSES):
        actual = np.asarray(y)==c
        for b in range(bins):
            mask = (np.minimum((p[:,i]*bins).astype(int),bins-1)==b)
            if mask.any():
                rows.append({'class':c,'bin':b,'n':int(mask.sum()),'mean_probability':float(p[mask,i].mean()),'observed_frequency':float(actual[mask].mean())})
    frame = pd.DataFrame(rows)
    ece = sum(g.n.dot((g.mean_probability-g.observed_frequency).abs())/g.n.sum() for _,g in frame.groupby('class'))/3
    return frame,float(ece)

def main():
    out=ROOT/'results/advanced'
    out.mkdir(parents=True,exist_ok=True)
    df,audit=load_matches(ROOT/'data/matches.csv')
    df=make_features(df)
    seasons=sorted(df.season.unique())
    scores, predictions, tuning, calibration, reliability_rows=[],[],[],[],[]
    for test_season in seasons[3:]:
        val_season=seasons[seasons.index(test_season)-1]
        fit=df[df.season<val_season]
        val=df[df.season==val_season]
        train=df[df.season<test_season]
        test=df[df.season==test_season]
        assert fit.date.max()<val.date.min() and val.date.max()<test.date.min()
        split={'test_season':test_season,'validation_season':val_season,'fit_max_date':str(fit.date.max().date()),'validation_min_date':str(val.date.min().date()),'validation_max_date':str(val.date.max().date()),'test_min_date':str(test.date.min().date()),'n_fit':len(fit),'n_validation':len(val),'n_refit':len(train),'n_test':len(test)}
        outputs={'frequency':np.tile([(train.target==c).mean() for c in CLASSES],(len(test),1))}
        for group,columns in GROUPS.items():
            candidates=[]
            for c in CONFIG['C_grid']:
                m=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000))
                m.fit(fit[columns],fit.target)
                loss=log_loss(val.target,probabilities(m,val[columns]),labels=CLASSES)
                candidates.append((loss,c,m))
                tuning.append({**split,'model':group,'parameter':'C','value':c,'validation_log_loss':loss})
            _,best_c,frozen=min(candidates,key=lambda x:(x[0],x[1]))
            refit=make_pipeline(StandardScaler(),LogisticRegression(C=best_c,max_iter=2000))
            refit.fit(train[columns],train.target)
            outputs[group]=probabilities(refit,test[columns])
            if group=='elo_form':
                val_p=probabilities(frozen,val[columns])
                optimized=minimize_scalar(lambda t:log_loss(val.target,temperature_scale(val_p,t),labels=CLASSES),bounds=CONFIG['temperature_bounds'],method='bounded')
                raw=probabilities(frozen,test[columns])
                outputs['calibration_raw']=raw
                outputs['calibration_temperature']=temperature_scale(raw,float(optimized.x))
                calibration.append({**split,'selected_C':best_c,'temperature':float(optimized.x),'validation_log_loss_before':log_loss(val.target,val_p,labels=CLASSES),'validation_log_loss_after':float(optimized.fun)})
        candidates=[]
        for alpha in CONFIG['poisson_alpha_grid']:
            models=poisson_fit(fit,FEATURES,alpha)
            loss=log_loss(val.target,poisson_predict(models,val[FEATURES]),labels=CLASSES)
            candidates.append((loss,alpha))
            tuning.append({**split,'model':'poisson_goals','parameter':'alpha','value':alpha,'validation_log_loss':loss})
        _,best_alpha=min(candidates)
        outputs['poisson_goals']=poisson_predict(poisson_fit(train,FEATURES,best_alpha),test[FEATURES])
        for name,p in outputs.items():
            assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1)
            bins,ece=reliability(test.target,p,CONFIG['calibration_bins'])
            bins['season']=test_season
            bins['model']=name
            reliability_rows.append(bins)
            rec=recall_score(test.target,np.array(CLASSES)[p.argmax(axis=1)],labels=CLASSES,average=None,zero_division=0)
            scores.append({'season':test_season,'model':name,'n_test':len(test),**metrics(test.target,p),'ece_macro':ece,**dict(zip(['recall_A','recall_D','recall_H'],rec))})
            for r,prob in zip(test.itertuples(),p):
                predictions.append({'season':test_season,'date':str(r.date.date()),'home':r.home,'away':r.away,'target':r.target,'model':name,**dict(zip(CLASSES,prob))})
    score=pd.DataFrame(scores)
    pred=pd.DataFrame(predictions)
    score.to_csv(out/'metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'calibration.csv',index=False)
    rel=pd.concat(reliability_rows,ignore_index=True)
    rel.to_csv(out/'reliability.csv',index=False)
    mean=score.groupby('model').mean(numeric_only=True)
    mean.to_csv(out/'summary.csv')
    wide=pred.pivot(index=['season','date','home','away','target'],columns='model',values=CLASSES)
    y=np.array([CLASSES.index(t) for t in wide.index.get_level_values('target')])
    losses={}
    for name in score.model.unique():
        p=np.column_stack([wide[c,name].to_numpy() for c in CLASSES])
        losses[name]=-np.log(np.clip(p[np.arange(len(p)),y],1e-15,1))
    weeks=pd.to_datetime(wide.index.get_level_values('date')).to_period('W').astype(str)
    blocks=[np.flatnonzero(weeks==w) for w in sorted(set(weeks))]
    rng=np.random.default_rng(CONFIG['seed'])
    comparisons=[]
    pairs=[(m,'elo') for m in ['form_only','elo_points','elo_goals','elo_form','poisson_goals']]+[('calibration_temperature','calibration_raw')]
    for candidate,reference in pairs:
        delta=losses[candidate]-losses[reference]
        samples=[float(delta[np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])].mean()) for _ in range(CONFIG['bootstrap_repeats'])]
        lo,hi=np.quantile(samples,[.025,.975])
        comparisons.append({'candidate':candidate,'reference':reference,'delta_log_loss':float(delta.mean()),'ci95_low':lo,'ci95_high':hi})
    pd.DataFrame(comparisons).to_csv(out/'comparisons.csv',index=False)
    metadata={'protocol_version':'0.2','run_date':'2026-10-04','data_sha256':hashlib.sha256((ROOT/'data/matches.csv').read_bytes()).hexdigest(),'config':CONFIG,'feature_groups':GROUPS,'audit':audit,'test_seasons':seasons[3:],'calibration_design':'Fit before validation season; select C and temperature on validation; frozen model and temperature tested on next season. Raw uses identical fitted base model. Other models refit on all seasons before test.','limitations':['Retrospective exploratory evaluation: these seasons have already been viewed in pilot.','Single league; independent Poisson goals assumed.','Week bootstrap does not remove all temporal dependence; no multiple-comparison correction.','Temperature selection and C selection share validation season.']}
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    metadata['versions']={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}
    metadata['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharex=True,sharey=True)
    for ax,c in zip(axes,CLASSES):
        for name in ['calibration_raw','calibration_temperature']:
            g=rel[(rel.model==name)&(rel['class']==c)].copy()
            g['weighted_p']=g.n*g.mean_probability
            g['weighted_y']=g.n*g.observed_frequency
            agg=g.groupby('bin')[['n','weighted_p','weighted_y']].sum()
            agg=agg[agg.n>=20]  # Sparse bins stay in CSV but cannot support a useful curve.
            ax.plot(agg.weighted_p/agg.n,agg.weighted_y/agg.n,'o-',label=name)
        ax.plot([0,1],[0,1],'k--',alpha=.4)
        ax.set_title({'A':'Away win','D':'Draw','H':'Home win'}[c])
        ax.set_xlabel('Predicted probability')
    axes[0].set_ylabel('Observed frequency')
    axes[-1].legend(fontsize=7)
    fig.suptitle('Reliability curves; bins with at least 20 matches',fontsize=10)
    fig.tight_layout()
    fig.savefig(out/'calibration.png',dpi=160)
    print(mean[['accuracy','log_loss','brier','ece_macro','recall_D']].to_string())
    print(pd.DataFrame(comparisons).to_string(index=False))

if __name__=='__main__': main()
