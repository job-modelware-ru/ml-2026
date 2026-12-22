"""Ordered categorical boosting with past-only stopping and monthly refits."""
import json
import hashlib
from itertools import product
from types import SimpleNamespace
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostClassifier,Pool
from adjusted_players import load
from advanced_experiment import probabilities,temperature_scale
from dynamic_xg_experiment import build_ratings,COLUMNS
from experiment import ROOT,CLASSES
from historical_valuations import FEATURES as VALUE
from import_lineups import CACHE,KEYS,digest
from independent_search import sample_weights
from lineup_strong_experiment import split
from market_gap_experiment import MARKET
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before
from multihorizon_experiment import forecast
from wide_calendar import build,WIDE

NUMERIC=COLUMNS+VALUE+WIDE
CATEGORICAL=['league','home','away']
FEATURES=NUMERIC+CATEGORICAL
GRID=[dict(depth=d,l2_leaf_reg=l,half_life=h) for d,l,h in product([3,5,7],[30.,10.],[None,730,365])]


def ordered(frame):
    return frame.sort_values(['date','league','home','away']).reset_index(drop=True)


def pool(frame,half_life=None,training=False):
    values=frame[FEATURES].copy()
    for c in CATEGORICAL:values[c]=values[c].astype(str)
    return Pool(values,label=frame.target.to_numpy(),cat_features=CATEGORICAL,
        weight=sample_weights(frame,half_life) if training else None)


def model(config,iterations):
    return CatBoostClassifier(loss_function='MultiClass',learning_rate=.03,iterations=int(iterations),
        depth=int(config['depth']),l2_leaf_reg=float(config['l2_leaf_reg']),
        has_time=True,boosting_type='Ordered',random_seed=42,thread_count=4,
        allow_writing_files=False,verbose=False)


def predict(m,frame):
    p=m.predict_proba(pool(frame))[:,[list(m.classes_).index(c) for c in CLASSES]]
    if not(np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)):raise ValueError('Invalid forecast')
    return p


def select_classifier(fit,val,season,cache):
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(pd.concat([fit[FEATURES+['target']],val[FEATURES+['target']]]),index=True).values.tobytes()).hexdigest()
    rows=[];best_p=None;best_config=None;best_loss=np.inf;curves=[]
    for index,config in enumerate(GRID):
        key=hashlib.sha256(json.dumps(dict(config=config,fingerprint=fingerprint,version=catboost.__version__),sort_keys=True).encode()).hexdigest()
        meta=cache/f'{season}_{key}.json';npypath=cache/f'{season}_{key}.npy'
        if meta.exists() and npypath.exists():
            result=json.loads(meta.read_text());p=np.load(npypath)
        else:
            m=model(config,1500)
            m.fit(pool(fit,config['half_life'],True),eval_set=pool(val),early_stopping_rounds=100,use_best_model=True)
            p=predict(m,val)
            result=dict(**config,iterations=int(m.tree_count_),validation_log_loss=float(individual_loss(p,encode(val)).mean()),
                validation_curve=m.get_evals_result()['validation']['MultiClass'])
            np.save(npypath,p);meta.write_text(json.dumps(result)+'\n')
        row={k:v for k,v in result.items() if k!='validation_curve'}
        rows.append(dict(season=season,candidate=index,**row))
        curves.extend(dict(season=season,candidate=index,iteration=i+1,validation_log_loss=loss)
                      for i,loss in enumerate(result['validation_curve']))
        if result['validation_log_loss']<best_loss:
            best_loss=result['validation_log_loss'];best_config=row;best_p=p
        print('candidate',season,index+1,'/',len(GRID),'loss',result['validation_log_loss'],'trees',result['iterations'],flush=True)
    for row in rows:
        row['selected']=all(row[k]==best_config[k] for k in ['depth','l2_leaf_reg','half_life'])
    return best_config,best_p,rows,curves


def base_rolling(data,season,params,fitlog,phase):
    test=ordered(data[data.season==season]);records=[];values=[]
    for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
        cutoff=month.start_time;train=ordered(training_before(data,cutoff))
        p=forecast(train,batch,NUMERIC,params)
        records.append(batch[KEYS+['target']]);values.append(p)
        fitlog.append(dict(season=season,phase=phase,model='base',month=str(month),cutoff=str(cutoff.date()),train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch)))
    return pd.concat(records,ignore_index=True),np.concatenate(values)


def choose_mixture(p,q,y):
    rows=[]
    for weight in [0.,.25,.5,.75,1.]:
        for temperature in [1.,.9,1.1]:
            loss=individual_loss(temperature_scale(weight*p+(1-weight)*q,temperature),y).mean()
            rows.append(dict(boost_weight=weight,temperature=temperature,validation_log_loss=float(loss)))
    index=min(range(len(rows)),key=lambda i:rows[i]['validation_log_loss'])
    for i,row in enumerate(rows):row['selected']=i==index
    return rows[index],rows


def main():
    out=ROOT/'results/categorical_boosting';out.mkdir(parents=True,exist_ok=True)
    cache=ROOT/'artifacts/models/categorical_search';cache.mkdir(parents=True,exist_ok=True)
    data,_=load();raw=pd.read_csv(CACHE/'games.csv.gz',parse_dates=['date'])
    games=raw[(raw.competition_type=='domestic_league')|((raw.competition_id=='CL')&raw['round'].str.startswith('Group',na=False))].copy()
    games=games[games.date<=data.date.max()];correction=data.set_index('game_id').date;mask=games.game_id.isin(correction.index)
    games.loc[mask,'date']=games.loc[mask,'game_id'].map(correction)
    values=pd.read_csv(ROOT/'results/historical_valuations/features_lag30.csv',parse_dates=['date'])
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    wide_settings=pd.read_csv(ROOT/'results/wide_calendar/fits.csv').drop_duplicates('season').set_index('season')
    regression={r['season']:SimpleNamespace(**{p:r[p] for p in ['C','alpha','score_weight']}) for r in json.loads((ROOT/'results/historical_valuations/selection.json').read_text())}
    tuning=[];mixing=[];fitlog=[];outputs=[];validation_outputs=[];selections=[];curves=[]
    for s in settings.itertuples():
        ws=wide_settings.loc[s.season]
        frame=data.merge(build_ratings(data,s.eta),on=KEYS,validate='one_to_one').merge(values,on=KEYS,validate='one_to_one').merge(build(data,games,int(ws.K),int(ws.H)),on=KEYS,validate='one_to_one')
        fit,val,test=split(frame,s.season);fit=ordered(fit);val=ordered(val)
        config,p,rows,curve=select_classifier(fit,val,s.season,cache)
        tuning.extend(rows);curves.extend(curve)
        val_base,q=base_rolling(frame,val.season.iloc[0],regression[s.season],fitlog,'validation')
        pd.testing.assert_frame_equal(val[KEYS+['target']].reset_index(drop=True),val_base.reset_index(drop=True))
        mixture,rows=choose_mixture(p,q,encode(val));mixing.extend(dict(season=s.season,**r) for r in rows)
        selections.append(dict(season=s.season,classifier=config,mixture=mixture))
        v=val[KEYS+['target']].copy().assign(test_season=s.season)
        v[[f'boost_{c}' for c in CLASSES]]=p;v[[f'base_{c}' for c in CLASSES]]=q;validation_outputs.append(v)
        test=ordered(test)
        for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
            cutoff=month.start_time;train=ordered(training_before(frame,cutoff))
            assert train.date.max()<cutoff<=batch.date.min()
            m=model(config,config['iterations'])
            # Deliberately no eval_set and no test-based early stopping.
            m.fit(pool(train,config['half_life'],True),use_best_model=False)
            p=predict(m,batch);q=forecast(train,batch,NUMERIC,regression[s.season])
            hybrid=temperature_scale(mixture['boost_weight']*p+(1-mixture['boost_weight'])*q,mixture['temperature'])
            part=batch[KEYS+['target']].copy()
            for name,prob in [('boost',p),('replay_v35',q),('hybrid',hybrid)]:part[[f'{name}_{c}' for c in CLASSES]]=prob
            outputs.append(part)
            fitlog.append(dict(season=s.season,phase='test',model='boost_and_base',month=str(month),cutoff=str(cutoff.date()),
                train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch),iterations=config['iterations'],test_eval_set_used=False))
            print('test month',s.season,str(month),flush=True)
        print('completed season',s.season,selections[-1],flush=True)
    pred=pd.concat(outputs,ignore_index=True);control=pd.read_csv(ROOT/'results/wide_calendar/predictions.csv',parse_dates=['date'])
    pred=pred.merge(control[KEYS+['target']+MARKET+[f'wide_{c}' for c in CLASSES]],on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    np.testing.assert_allclose(pred[[f'replay_v35_{c}' for c in CLASSES]],pred[[f'wide_{c}' for c in CLASSES]],atol=1e-8)
    metrics=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],*[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy();market=g[MARKET].to_numpy();base=g[[f'wide_{c}' for c in CLASSES]].to_numpy()
        for name in ['hybrid','boost','wide','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y);dm=loss-individual_loss(market,y);lo,hi=interval(dm,weeks)
            db=loss-individual_loss(base,y);bl,bh=interval(db,weeks)
            metrics.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                delta_market=dm.mean(),market_low=lo,market_high=hi,delta_previous=db.mean(),previous_low=bl,previous_high=bh))
    metrics=pd.DataFrame(metrics)
    for name,table in [('predictions',pred),('metrics',metrics),('tuning',pd.DataFrame(tuning)),('ensemble_tuning',pd.DataFrame(mixing)),
                       ('fits',pd.DataFrame(fitlog)),('validation_predictions',pd.concat(validation_outputs)),('validation_curves',pd.DataFrame(curves))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/categorical_boosting.py','docs/categorical_boosting_protocol.md','requirements-catboost.txt','results/historical_valuations/features_lag30.csv','results/wide_calendar/run.json']
    (out/'run.json').write_text(json.dumps(dict(protocol='3.8',protocol_commit='d410619',run_date='2026-11-29',catboost_version=catboost.__version__,
        n_matches=len(pred),market_used_for_fit_or_selection=False,test_used_for_early_stopping=False,features=FEATURES,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':main()
