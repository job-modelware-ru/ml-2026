"""Team attack/defence, recency, low-score correction and decision trade-offs."""
from pathlib import Path
import json
import hashlib
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import log_loss, f1_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score
from experiment import ROOT, CLASSES, load_matches, metrics
from advanced_experiment import goal_probabilities

CONFIG={'alpha_grid':[.01,.1,1.],'half_life_days':[365,730,None],'rho_bounds':[-.1,.1],'draw_weight_grid':[1.,1.25,1.5,1.75,2.,2.5],'seed':42,'bootstrap_repeats':2000}

def goal_rows(df):
    home=pd.DataFrame({'attack':df.home.to_numpy(),'defence':df.away.to_numpy(),'home':1})
    away=pd.DataFrame({'attack':df.away.to_numpy(),'defence':df.home.to_numpy(),'home':0})
    return pd.concat([home,away],ignore_index=True)

def fit_team_model(df,alpha,half_life):
    encoder=ColumnTransformer([('teams',OneHotEncoder(handle_unknown='ignore'),['attack','defence']),('field','passthrough',['home'])])
    model=make_pipeline(encoder,PoissonRegressor(alpha=alpha,max_iter=2000,tol=1e-7))
    age=(df.date.max()-df.date).dt.days.to_numpy()
    weights=np.ones(len(df)) if half_life is None else 2.**(-age/half_life)
    model.fit(goal_rows(df),np.r_[df.home_goals,df.away_goals],poissonregressor__sample_weight=np.r_[weights,weights])
    return model

def rates(model,df):
    predicted=model.predict(goal_rows(df))
    return predicted[:len(df)],predicted[len(df):]

def corrected_probabilities(h,a,rho):
    h,a=np.asarray(h),np.asarray(a)
    factors=np.column_stack([1-h*a*rho,1+h*rho,1+a*rho,np.full(len(h),1-rho)])
    if (factors<=0).any():
        raise ValueError('Low-score correction creates a nonpositive score probability')
    p=goal_probabilities(h,a)
    change=np.exp(-h-a)*h*a*rho
    p=p+np.column_stack([change,-2*change,change])
    if (p<0).any() or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Invalid corrected outcome probabilities')
    return p

def select_rho(y,h,a):
    lower=max(CONFIG['rho_bounds'][0],float(np.max(-1/h)),float(np.max(-1/a)))+1e-8
    upper=min(CONFIG['rho_bounds'][1],float(np.min(1/(h*a))),1.)-1e-8
    opt=minimize_scalar(lambda rho:log_loss(y,corrected_probabilities(h,a,rho),labels=CLASSES),bounds=(lower,upper),method='bounded')
    candidates=[(log_loss(y,corrected_probabilities(h,a,0.),labels=CLASSES),0.),(float(opt.fun),float(opt.x))]
    return min(candidates)[1]

def decisions(p,draw_weight=1.):
    weighted=p.copy()
    weighted[:,1]*=draw_weight
    return np.array(CLASSES)[weighted.argmax(axis=1)]

def select_draw_weight(y,p):
    candidates=[(f1_score(y,decisions(p,w),labels=CLASSES,average='macro',zero_division=0),w) for w in CONFIG['draw_weight_grid']]
    return max(candidates,key=lambda item:(item[0],-item[1]))[1]

def evaluate(y,p,action):
    out=metrics(y,p)
    out.update(accuracy=accuracy_score(y,action),macro_f1=f1_score(y,action,labels=CLASSES,average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,action),recall_D=recall_score(np.asarray(y)=='D',action=='D',zero_division=0),precision_D=precision_score(np.asarray(y)=='D',action=='D',zero_division=0),predicted_draws=int((action=='D').sum()),actual_draws=int((np.asarray(y)=='D').sum()),draw_brier=float(np.mean((p[:,1]-(np.asarray(y)=='D'))**2)),draw_log_loss=log_loss(np.asarray(y)=='D',np.column_stack([1-p[:,1],p[:,1]]),labels=[False,True]))
    return out

def main():
    out=ROOT/'results/draws'
    out.mkdir(parents=True,exist_ok=True)
    df,audit=load_matches(ROOT/'data/matches.csv')
    seasons=sorted(df.season.unique())
    previous=pd.read_csv(ROOT/'results/advanced/predictions.csv')
    scores,predictions,tuning,selections=[],[],[],[]
    for test_season in seasons[3:]:
        val_season=seasons[seasons.index(test_season)-1]
        fit=df[df.season<val_season]
        val=df[df.season==val_season]
        train=df[df.season<test_season]
        test=df[df.season==test_season]
        assert fit.date.max()<val.date.min()<val.date.max()<test.date.min()
        candidates=[]
        for alpha in CONFIG['alpha_grid']:
            for half_life in CONFIG['half_life_days']:
                model=fit_team_model(fit,alpha,half_life)
                h,a=rates(model,val)
                loss=log_loss(val.target,goal_probabilities(h,a),labels=CLASSES)
                candidates.append((loss,alpha,half_life,model))
                tuning.append({'test_season':test_season,'validation_season':val_season,'alpha':alpha,'half_life_days':half_life,'validation_log_loss':loss})
        _,alpha,half_life,frozen=min(candidates,key=lambda x:x[0])
        hval,aval=rates(frozen,val)
        rho=select_rho(val.target,hval,aval)
        corrected_val=corrected_probabilities(hval,aval,rho)
        draw_weight=select_draw_weight(val.target,corrected_val)
        selections.append({'season':test_season,'validation_season':val_season,'alpha':alpha,'half_life_days':half_life,'rho':rho,'draw_weight':draw_weight,'n_fit':len(fit),'n_validation':len(val),'n_refit':len(train),'n_test':len(test),'fit_max_date':str(fit.date.max().date()),'validation_max_date':str(val.date.max().date()),'test_min_date':str(test.date.min().date()),'validation_raw_log_loss':log_loss(val.target,goal_probabilities(hval,aval),labels=CLASSES),'validation_corrected_log_loss':log_loss(val.target,corrected_val,labels=CLASSES)})
        refit=fit_team_model(train,alpha,half_life)
        h,a=rates(refit,test)
        hfreeze,afreeze=rates(frozen,test)
        raw=goal_probabilities(hfreeze,afreeze)
        corrected=corrected_probabilities(hfreeze,afreeze,rho)
        elo=previous[(previous.season==test_season)&(previous.model=='elo')].merge(test[['date','home','away']],on=['home','away'],how='right',suffixes=('_stored',''))
        elo=elo.set_index(['home','away']).loc[pd.MultiIndex.from_frame(test[['home','away']])]
        assert len(elo)==len(test) and not elo[CLASSES].isna().any().any()
        assert (pd.to_datetime(elo.date_stored).to_numpy()==test.date.to_numpy()).all()
        outputs={'elo_reference':(elo[CLASSES].to_numpy(),1.),'team_poisson_refit':(goal_probabilities(h,a),1.),'team_poisson_frozen':(raw,1.),'low_score_corrected':(corrected,1.),'draw_decision_weighted':(corrected,draw_weight)}
        for name,(p,weight) in outputs.items():
            action=decisions(p,weight)
            scores.append({'season':test_season,'model':name,'n_test':len(test),**evaluate(test.target,p,action)})
            for row,prob,choice in zip(test.itertuples(),p,action):
                predictions.append({'season':test_season,'date':str(row.date.date()),'home':row.home,'away':row.away,'target':row.target,'model':name,'decision':choice,**dict(zip(CLASSES,prob))})
        print(f'{test_season}: alpha={alpha}, half-life={half_life}, rho={rho:.4f}, draw weight={draw_weight}')
    table=pd.DataFrame(scores)
    pred=pd.DataFrame(predictions)
    table.to_csv(out/'metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
    summary=table.groupby('model').mean(numeric_only=True)
    summary.to_csv(out/'summary.csv')
    # Pair by fixture keys, not incidental row ordering.
    keys=['season','date','home','away','target']
    indexed={name:g.set_index(keys).sort_index() for name,g in pred.groupby('model')}
    reference=indexed['elo_reference']
    y=reference.index.get_level_values('target').to_numpy()
    target_index=np.array([CLASSES.index(t) for t in y])
    weeks=pd.to_datetime(reference.index.get_level_values('date')).to_period('W').astype(str)
    blocks=[np.flatnonzero(weeks==w) for w in sorted(set(weeks))]
    rng=np.random.default_rng(CONFIG['seed'])
    comparisons=[]
    for candidate,baseline in [('team_poisson_refit','elo_reference'),('low_score_corrected','team_poisson_frozen'),('draw_decision_weighted','low_score_corrected')]:
        left=indexed[candidate].reindex(reference.index)
        right=indexed[baseline].reindex(reference.index)
        assert not left.isna().any().any() and not right.isna().any().any()
        loss_left=-np.log(left[CLASSES].to_numpy()[np.arange(len(y)),target_index])
        loss_right=-np.log(right[CLASSES].to_numpy()[np.arange(len(y)),target_index])
        a_left,a_right=left.decision.to_numpy(),right.decision.to_numpy()
        loss_samples,f1_samples=[],[]
        for _ in range(CONFIG['bootstrap_repeats']):
            idx=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])
            loss_samples.append(float((loss_left[idx]-loss_right[idx]).mean()))
            f1_samples.append(f1_score(y[idx],a_left[idx],labels=CLASSES,average='macro',zero_division=0)-f1_score(y[idx],a_right[idx],labels=CLASSES,average='macro',zero_division=0))
        for metric,value,samples in [('log_loss',float((loss_left-loss_right).mean()),loss_samples),('macro_f1',float(f1_score(y,a_left,labels=CLASSES,average='macro',zero_division=0)-f1_score(y,a_right,labels=CLASSES,average='macro',zero_division=0)),f1_samples)]:
            lo,hi=np.quantile(samples,[.025,.975])
            comparisons.append({'candidate':candidate,'reference':baseline,'metric':metric,'delta':value,'ci95_low':lo,'ci95_high':hi})
    pd.DataFrame(comparisons).to_csv(out/'comparisons.csv',index=False)
    metadata={'protocol_version':'0.3','run_date':'2026-10-04','config':CONFIG,'audit':audit,'data_sha256':hashlib.sha256((ROOT/'data/matches.csv').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ROOT/'docs/draw_protocol.md').read_bytes()).hexdigest(),'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'limitations':['Previously explored seasons, retrospective evaluation.','Low-score correction is post-fit and frozen, not full joint Dixon-Coles estimation.','Draw decision prioritizes macro F1, not probability accuracy.','Weekly bootstrap intervals exploratory and unadjusted for multiple comparisons.']}
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary[['accuracy','macro_f1','log_loss','recall_D','precision_D','predicted_draws']].to_string())
    print(pd.DataFrame(comparisons).to_string(index=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,g in table.groupby('model'):
        axes[0].plot(g.season.str.replace('epl_',''),g.macro_f1,'o-',label=name)
        axes[1].plot(g.season.str.replace('epl_',''),g.recall_D,'o-',label=name)
    axes[0].set_ylabel('Macro F1')
    axes[1].set_ylabel('Draw recall')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/'draw_comparison.png',dpi=160)

if __name__=='__main__':main()
