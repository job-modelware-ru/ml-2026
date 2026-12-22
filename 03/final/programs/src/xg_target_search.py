"""Fit nonnegative xG targets rather than goals; select only on the past."""
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from advanced_experiment import temperature_scale
from dynamic_xg_experiment import build_ratings,COLUMNS
from enriched_features_experiment import all_league_features,load_enriched
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from independent_search import HALF_LIVES,sample_weights,forecast
from lineup_strong_experiment import split
from market_gap_experiment import TEAMS,MARKET,score_probs
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before


def xg_forecast(train,test,alpha,half):
    train=train.dropna(subset=['home_xg','away_xg'])
    weight=sample_weights(train,half)
    def model(target):
        encoder=ColumnTransformer([('history',StandardScaler(),COLUMNS),
            ('teams',OneHotEncoder(handle_unknown='ignore'),TEAMS)])
        m=make_pipeline(encoder,PoissonRegressor(alpha=alpha,max_iter=1000,tol=1e-8))
        return m.fit(train,train[target],poissonregressor__sample_weight=weight)
    return score_probs(tuple(model(t) for t in ['home_xg','away_xg']),test)


def choose_xg(fit,val):
    candidates=[];y=encode(val)
    for half in HALF_LIVES:
        for alpha in [.001,.01,.1,1.]:
            p=xg_forecast(fit,val,alpha,half)
            candidates.append((individual_loss(p,y).mean(),len(candidates),alpha,half,p))
    best=min(candidates,key=lambda r:r[:2])
    rows=[dict(alpha=a,half_life=h,validation_log_loss=l,selected=i==best[1]) for l,i,a,h,_ in candidates]
    return best[2],best[3],best[4],rows


def main():
    out=ROOT/'results/xg_target_search';out.mkdir(parents=True,exist_ok=True)
    team=all_league_features(load_enriched())
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    previous={r['season']:r for r in json.loads((ROOT/'results/independent_search/selection.json').read_text())}
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    forecasts=[];tuning=[];mixing=[];fits=[];selection=[]
    for s in settings.itertuples():
        data=team.merge(build_ratings(team,s.eta),on=KEYS,validate='one_to_one')
        fit,val,test=split(data,s.season)
        a,h,p,rows=choose_xg(fit,val)
        params=previous[s.season]['components']['logistic']
        lp=forecast(fit,val,'logistic',params['value'],params['half_life'])
        candidates=[];y=encode(val)
        for w in [0.,.25,.5,.75,1.]:
            for t in [1.,.9,1.1]:
                loss=individual_loss(temperature_scale(w*p+(1-w)*lp,t),y).mean()
                candidates.append(dict(xg_weight=w,temperature=t,validation_log_loss=loss))
        index=min(range(len(candidates)),key=lambda i:candidates[i]['validation_log_loss'])
        for i,r in enumerate(candidates):r['selected']=i==index
        best=candidates[index]
        tuning.extend(dict(season=s.season,**r) for r in rows)
        mixing.extend(dict(season=s.season,**r) for r in candidates)
        selection.append(dict(season=s.season,alpha=a,half_life=h,logistic=params,ensemble=best))
        test=test.copy();test['month']=test.date.dt.to_period('M')
        for month,batch in test.groupby('month',sort=True):
            cutoff=month.start_time;train=training_before(data,cutoff)
            assert train.date.max()<cutoff<=batch.date.min()
            q=xg_forecast(train,batch,a,h)
            lp=forecast(train,batch,'logistic',params['value'],params['half_life'])
            p=temperature_scale(best['xg_weight']*q+(1-best['xg_weight'])*lp,best['temperature'])
            part=batch[KEYS+['target']].copy()
            for name,values in [('xg_search',p),('xg_score',q)]:
                assert np.isfinite(values).all() and (values>0).all() and np.allclose(values.sum(1),1)
                part[[f'{name}_{c}' for c in CLASSES]]=values
            forecasts.append(part)
            fits.append(dict(season=s.season,month=str(month),cutoff=str(cutoff.date()),train_end=str(train.date.max().date()),
                n_train=len(train),n_missing_xg=int(train[['home_xg','away_xg']].isna().any(axis=1).sum()),n_test=len(batch)))
        print(s.season,selection[-1],flush=True)
    pred=pd.concat(forecasts,ignore_index=True).merge(control[KEYS+['target']+[f'monthly_{c}' for c in CLASSES]+MARKET],
        on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],
                    *[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        market=g[MARKET].to_numpy();base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy()
        for name in ['xg_search','xg_score','monthly','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);d=loss-individual_loss(market,y);lo,hi=interval(d,weeks)
            db=loss-individual_loss(base,y);bl,bh=interval(db,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_market=d.mean(),market_low=lo,market_high=hi,
                delta_base=db.mean(),base_low=bl,base_high=bh,point_market_level=bool(d.mean()<=0),historical_market_criterion=bool(hi<=0)))
    metrics=pd.DataFrame(rows)
    for name,frame in [('predictions',pred),('metrics',metrics),('tuning',pd.DataFrame(tuning)),
                       ('ensemble_tuning',pd.DataFrame(mixing)),('fits',pd.DataFrame(fits))]:frame.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    paths=['src/xg_target_search.py','docs/xg_target_protocol.md','data/enriched_matches.csv',
        'results/independent_search/selection.json','results/monthly_adaptation/predictions.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.1',protocol_commit='e9fdd53',run_date='2026-11-22',n_matches=len(pred),
        market_used_for_training_or_selection=False,primary='xg_search_minus_market',sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics[metrics.scope=='all'].to_string(index=False))


if __name__=='__main__':main()
