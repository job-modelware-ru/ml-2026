"""Train an independent outcome/score ensemble, then benchmark against early odds."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from advanced_experiment import goal_probabilities, probabilities
from draw_experiment import decisions, evaluate
from enriched_features_experiment import GROUPS, all_league_features, load_enriched
from experiment import CLASSES, ROOT
from import_lineups import KEYS, digest
from lineup_strong_experiment import SEASONS, split
from market_residual import MARKET, encode, individual_loss, interval
from transfer_experiment import new_classifier

FEATURES = GROUPS['full']
TEAMS = ['league','home','away']
MARKET_PATH = ROOT/'results/market_backtest/market_matches.csv'


def fit_score(train, alpha):
    def build():
        encoder = ColumnTransformer([('history', StandardScaler(), FEATURES),
                                     ('teams', OneHotEncoder(handle_unknown='ignore'), TEAMS)])
        return make_pipeline(encoder, PoissonRegressor(alpha=alpha,max_iter=1000,tol=1e-8))
    return tuple(build().fit(train,train[target]) for target in ['home_goals','away_goals'])


def score_probs(models, frame):
    return goal_probabilities(*(model.predict(frame) for model in models))


def benchmark_join(predictions, market):
    joined = predictions.merge(market[KEYS+['target']+MARKET],on=KEYS,how='left',validate='many_to_one',suffixes=('','_market'))
    if not (joined.target==joined.target_market).all() or joined[MARKET].isna().any().any():
        raise ValueError('Market matches or results do not align')
    q = joined[MARKET].to_numpy()
    if not np.isfinite(q).all() or (q<=0).any() or not np.allclose(q.sum(axis=1),1.):
        raise ValueError('Invalid market probabilities')
    return joined.drop(columns='target_market')


def train_forecasts(data):
    forecasts,tuning,splits = [],[],[]
    for season in SEASONS:
        fit,val,test = split(data,season)
        y = encode(val)
        for name,part in [('fit',fit),('validation',val),('test',test)]:
            splits.append({'season':season,'part':name,'n':len(part),'start':str(part.date.min().date()),'end':str(part.date.max().date())})
        candidates = []
        for c in [.1,1.,10.]:
            p = probabilities(new_classifier(c).fit(fit[FEATURES],fit.target),val[FEATURES])
            candidates.append((individual_loss(p,y).mean(),c,p))
        _,c,logistic_val = min(candidates,key=lambda r:r[:2])
        tuning.extend({'season':season,'parameter':'C','value':v,'validation_log_loss':loss,'selected':v==c} for loss,v,_ in candidates)
        candidates = []
        for alpha in [.001,.01,.1,1.]:
            p = score_probs(fit_score(fit,alpha),val)
            candidates.append((individual_loss(p,y).mean(),alpha,p))
        _,alpha,score_val = min(candidates,key=lambda r:r[:2])
        tuning.extend({'season':season,'parameter':'alpha','value':v,'validation_log_loss':loss,'selected':v==alpha} for loss,v,_ in candidates)
        weights = [(individual_loss((1-w)*logistic_val+w*score_val,y).mean(),w) for w in np.linspace(0,1,11)]
        _,w = min(weights)
        tuning.extend({'season':season,'parameter':'score_weight','value':v,'validation_log_loss':loss,'selected':v==w} for loss,v in weights)
        train = pd.concat([fit,val],ignore_index=True)
        lp = probabilities(new_classifier(c).fit(train[FEATURES],train.target),test[FEATURES])
        sp = score_probs(fit_score(train,alpha),test)
        for name,p in [('logistic',lp),('score',sp),('ensemble',(1-w)*lp+w*sp)]:
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(axis=1),1.)
            frame = test[KEYS+['target']].copy().assign(model=name)
            frame[CLASSES] = p
            forecasts.append(frame)
    return pd.concat(forecasts,ignore_index=True),pd.DataFrame(tuning),pd.DataFrame(splits)


def metrics(pred):
    results = []
    for scope, frame in [('all',pred), *list(pred.groupby('league')), *list(pred.groupby('market_confidence',observed=True))]:
        ref = frame[frame.model=='logistic'].set_index(KEYS).sort_index()
        y = encode(ref)
        market = ref[MARKET].to_numpy()
        market_loss = individual_loss(market,y)
        base_loss = individual_loss(ref[CLASSES].to_numpy(),y)
        weeks = pd.to_datetime(ref.index.get_level_values('date')).to_period('W-SUN').astype(str).to_numpy()
        for name in ['market','logistic','score','ensemble']:
            p = market if name=='market' else frame[frame.model==name].set_index(KEYS).reindex(ref.index)[CLASSES].to_numpy()
            loss = individual_loss(p,y)
            market_delta, base_delta = loss-market_loss,loss-base_loss
            ml,mh = interval(market_delta,weeks)
            bl,bh = interval(base_delta,weeks)
            gap = (base_loss-market_loss).mean()
            results.append({'scope':scope,'model':name,'n':len(ref),**evaluate(ref.target,p,decisions(p)),
                            'delta_market':market_delta.mean(),'market_low':ml,'market_high':mh,
                            'delta_logistic':base_delta.mean(),'logistic_low':bl,'logistic_high':bh,
                            'gap_closed':-base_delta.mean()/gap if gap>0 else None})
    return pd.DataFrame(results)


def main():
    out = ROOT/'results/market_gap'
    out.mkdir(parents=True,exist_ok=True)
    pred,tuning,splits = train_forecasts(all_league_features(load_enriched()))
    assert len(pred)==3198*3
    pred = benchmark_join(pred,pd.read_csv(MARKET_PATH,parse_dates=['date']))
    pred['market_confidence'] = pd.cut(pred[MARKET].max(axis=1),[0.,.5,.7,1.],right=False,labels=['<0.50','0.50–<0.70','>=0.70'])
    summary = metrics(pred)
    for name,frame in [('predictions',pred),('tuning',tuning),('splits',splits),('metrics',summary)]:
        frame.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    paths = ['data/enriched_matches.csv','results/market_backtest/market_matches.csv','docs/market_gap_protocol.md',
             'src/market_gap_experiment.py','src/enriched_features_experiment.py','src/advanced_experiment.py',
             'src/lineup_strong_experiment.py','src/market_residual.py','requirements.txt']
    meta = {'protocol':'2.1','protocol_commit':'a114e1c','run_date':'2026-11-08','n_evaluation':3198,
            'market_used_in_fit':False,'features':FEATURES+TEAMS,'sha256':{p:digest(ROOT/p) for p in paths}}
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(tuning[tuning.selected].to_string(index=False))
    print(summary[['scope','model','n','log_loss','delta_market','market_low','market_high','delta_logistic','gap_closed']].to_string(index=False))


if __name__ == '__main__':
    main()
