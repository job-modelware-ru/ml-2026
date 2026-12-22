"""Shared slopes with regularized league deviations versus pooled/local fits."""
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from advanced_experiment import probabilities
from dynamic_xg_experiment import COLUMNS,build_ratings
from enriched_features_experiment import all_league_features,load_enriched
from experiment import ROOT,CLASSES
from hierarchical_outcomes import components
from import_lineups import KEYS,digest
from lineup_strong_experiment import split
from market_gap_experiment import MARKET,TEAMS,score_probs
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before

SCALES=[0.,.25,.5,1.]


class LeagueFeatures(TransformerMixin,BaseEstimator):
    def __init__(self,scale=0.,include_intercept=True):
        self.scale=scale
        self.include_intercept=include_intercept

    def fit(self,x,y=None):
        self.scaler_=StandardScaler().fit(x[COLUMNS])
        self.leagues_=sorted(x.league.unique())
        return self

    def transform(self,x):
        numeric=self.scaler_.transform(x[COLUMNS])
        if self.scale==0:return numeric
        blocks=[numeric]
        for league in self.leagues_:
            mask=(x.league.to_numpy()==league).astype(float)[:,None]
            blocks.append(self.scale*numeric*mask)
            if self.include_intercept:blocks.append(self.scale*mask)
        return np.column_stack(blocks)


def forecast(train,test,settings,scale):
    classifier=make_pipeline(LeagueFeatures(scale,True),LogisticRegression(C=settings.C,max_iter=2000))
    p=probabilities(classifier.fit(train,train.target),test)
    def goal(target):
        encoder=ColumnTransformer([('history',LeagueFeatures(scale,False),COLUMNS+['league']),
            ('teams',OneHotEncoder(handle_unknown='ignore'),TEAMS)])
        return make_pipeline(encoder,PoissonRegressor(alpha=settings.alpha,max_iter=1000,tol=1e-8)).fit(train,train[target])
    q=score_probs(tuple(goal(t) for t in ['home_goals','away_goals']),test)
    return (1-settings.score_weight)*p+settings.score_weight*q


def summarize(pred):
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],
                    *[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy();bl=individual_loss(base,y)
        bd,bw=components(base,y)
        for name in ['monthly','pooled','partial','separate','market']:
            p=g[MARKET].to_numpy() if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);d,w=components(p,y)
            lo,hi=interval(loss-bl,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_monthly=(loss-bl).mean(),ci_low=lo,ci_high=hi,
                delta_draw=(d-bd).mean(),delta_winner=(w-bw).mean(),
                delta_market=(loss-individual_loss(g[MARKET].to_numpy(),y)).mean()))
    return pd.DataFrame(rows)


def main():
    out=ROOT/'results/league_adaptation';out.mkdir(parents=True,exist_ok=True)
    team=all_league_features(load_enriched())
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv')
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    forecasts=[];tuning=[];fits=[]
    for s in settings[settings.selected].itertuples():
        data=team.merge(build_ratings(team,s.eta),on=KEYS,validate='one_to_one')
        fit,val,test=split(data,s.season)
        choices=[]
        for scale in SCALES:
            loss=individual_loss(forecast(fit,val,s,scale),encode(val)).mean()
            choices.append((loss,scale))
        _,selected=min(choices)
        tuning.extend(dict(season=s.season,scale=scale,validation_log_loss=loss,selected=scale==selected)
                      for loss,scale in choices)
        test=test.copy();test['month']=test.date.dt.to_period('M')
        for month,batch in test.groupby('month',sort=True):
            cutoff=month.start_time;train=training_before(data,cutoff)
            assert train.date.max()<cutoff<=batch.date.min()
            pooled=forecast(train,batch,s,0.)
            partial=pooled.copy() if selected==0 else forecast(train,batch,s,selected)
            separate=np.zeros_like(pooled)
            for league in sorted(batch.league.unique()):
                mask=(batch.league==league).to_numpy();local=train[train.league==league]
                separate[mask]=forecast(local,batch.loc[mask],s,0.)
                fits.append(dict(season=s.season,month=str(month),mode='separate',league=league,
                    n_train=len(local),n_test=int(mask.sum()),cutoff=str(cutoff.date()),
                    train_end=str(local.date.max().date()),scale=0.))
            part=batch[KEYS+['target']].copy()
            for name,p in [('pooled',pooled),('partial',partial),('separate',separate)]:
                assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
                part[[f'{name}_{c}' for c in CLASSES]]=p
            forecasts.append(part)
            fits.append(dict(season=s.season,month=str(month),mode='pooled/partial',league='all',
                n_train=len(train),n_test=len(batch),cutoff=str(cutoff.date()),train_end=str(train.date.max().date()),scale=selected))
        print(s.season,'selected scale',selected,flush=True)
    pred=pd.concat(forecasts,ignore_index=True).merge(control[KEYS+['target']+[f'monthly_{c}' for c in CLASSES]+MARKET],
        on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    np.testing.assert_allclose(pred[[f'pooled_{c}' for c in CLASSES]],pred[[f'monthly_{c}' for c in CLASSES]],atol=1e-8)
    metrics=summarize(pred)
    for name,frame in [('predictions',pred),('metrics',metrics),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits))]:
        frame.to_csv(out/f'{name}.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,scope in zip(axes,['all','league']):
        m=metrics[metrics.model.isin(['partial','separate']) &
                  (metrics.scope.eq('all') if scope=='all' else metrics.scope.str.startswith('league:'))].copy()
        x=m.delta_monthly.to_numpy()
        ax.errorbar(x,range(len(m)),xerr=[x-m.ci_low.to_numpy(),m.ci_high.to_numpy()-x],fmt='o',capsize=4)
        ax.set_yticks(range(len(m)),m.scope+' / '+m.model);ax.axvline(0,color='black',lw=1)
        ax.set_xlabel('Log loss difference vs pooled monthly; 95% weekly CI')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    paths=['src/league_adaptation.py','docs/league_adaptation_protocol.md','src/dynamic_xg_experiment.py',
        'data/enriched_matches.csv','results/dynamic_xg/selection.csv','results/monthly_adaptation/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='2.8',protocol_commit='b56249d',run_date='2026-11-22',
        primary='partial_minus_monthly',n_matches=len(pred),market_used_in_fit=False,
        pooled_control='passed',sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':main()
