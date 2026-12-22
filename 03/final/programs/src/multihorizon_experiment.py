"""Opponent-adjusted short form and reliability proxies on monthly v2.5."""
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from advanced_experiment import probabilities
from dynamic_xg_experiment import build_ratings, COLUMNS
from enriched_features_experiment import all_league_features, load_enriched
from experiment import ROOT, CLASSES
from hierarchical_outcomes import components
from import_lineups import KEYS, digest
from lineup_strong_experiment import split
from market_gap_experiment import score_probs, MARKET, TEAMS
from market_residual import encode, individual_loss, interval
from monthly_adaptation import training_before
from transfer_experiment import new_classifier

BETAS=[.1,.25,.5]
SHORT=[f'{side}_short_{kind}' for side in ['home','away'] for kind in ['attack','defense']]+['short_attack_gap','short_defense_gap']
RELIABILITY=[f'{side}_{kind}' for side in ['home','away'] for kind in ['log_history','xg_age','attack_variance','defense_variance']]
GROUPS={'short':COLUMNS+SHORT,'reliability':COLUMNS+RELIABILITY,'both':COLUMNS+SHORT+RELIABILITY}


def build_form(data,beta):
    rows=[]
    for _,league in data.groupby('league',sort=True):
        state={}
        for date,batch in league.groupby('date',sort=True):
            updates=[]
            for r in batch.itertuples():
                values={}
                for side,team in [('home',r.home),('away',r.away)]:
                    short,mean,second,n,last=state.get(team,(np.zeros(2),np.zeros(2),np.zeros(2),0,None))
                    values.update({f'{side}_short_attack':short[0],f'{side}_short_defense':short[1],
                        f'{side}_log_history':np.log1p(n),f'{side}_xg_age':min((date-last).days,365) if last is not None else 365,
                        f'{side}_attack_variance':max(second[0]-mean[0]**2,0),
                        f'{side}_defense_variance':max(second[1]-mean[1]**2,0)})
                values['short_attack_gap']=values['home_short_attack']-values['away_short_attack']
                values['short_defense_gap']=values['home_short_defense']-values['away_short_defense']
                rows.append({**{k:getattr(r,k) for k in KEYS},**values})
                xg=np.array([r.home_xg,r.away_xg]); mu=np.array([r.home_expected_xg,r.away_expected_xg])
                if np.isfinite(xg).all():
                    residual=np.clip((xg-mu)/np.maximum(1.,mu),-2,2)
                    updates.extend([(r.home,residual),(r.away,residual[::-1])])
            for team,residual in updates:
                short,mean,second,n,last=state.get(team,(np.zeros(2),np.zeros(2),np.zeros(2),0,None))
                state[team]=((1-beta)*short+beta*residual,.9*mean+.1*residual,
                             .9*second+.1*residual**2,n+1,date)
    return pd.DataFrame(rows)


def forecast(train,test,columns,settings):
    lp=probabilities(new_classifier(settings.C).fit(train[columns],train.target),test[columns])
    def model(target):
        encoder=ColumnTransformer([('history',StandardScaler(),columns),
                                   ('teams',OneHotEncoder(handle_unknown='ignore'),TEAMS)])
        return make_pipeline(encoder,PoissonRegressor(alpha=settings.alpha,max_iter=1000,tol=1e-8)).fit(train,train[target])
    sp=score_probs(tuple(model(t) for t in ['home_goals','away_goals']),test)
    p=(1-settings.score_weight)*lp+settings.score_weight*sp
    assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
    return p


def summarize(pred):
    groups=[('all',pred)]
    for axis in ['league','season','history_band']:
        groups.extend((f'{axis}:{v}',g) for v,g in pred.groupby(axis,observed=True))
    rows=[]
    for scope,g in groups:
        y=encode(g); weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy(); bl=individual_loss(base,y)
        bd,bw=components(base,y); market=g[MARKET].to_numpy()
        for name in ['monthly','short','reliability','both','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y); d,w=components(p,y)
            lo,hi=interval(loss-bl,weeks); dl,dh=interval(d-bd,weeks); wl,wh=interval(w-bw,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_monthly=(loss-bl).mean(),ci_low=lo,ci_high=hi,
                delta_draw=(d-bd).mean(),draw_low=dl,draw_high=dh,
                delta_winner=(w-bw).mean(),winner_low=wl,winner_high=wh,
                delta_market=(loss-individual_loss(market,y)).mean()))
    return pd.DataFrame(rows)


def main():
    out=ROOT/'results/multihorizon';out.mkdir(parents=True,exist_ok=True)
    team=all_league_features(load_enriched())
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv')
    control=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    tables=[]; tuning=[]; fits=[]; feature_tables=[]
    for s in settings[settings.selected].itertuples():
        long=team.merge(build_ratings(team,s.eta),on=KEYS,validate='one_to_one')
        variants={b:long.merge(build_form(long,b),on=KEYS,validate='one_to_one') for b in BETAS}
        for name,columns in GROUPS.items():
            choices=[]
            for beta in (BETAS if name!='reliability' else [.1]):
                fit,val,_=split(variants[beta],s.season)
                loss=individual_loss(forecast(fit,val,columns,s),encode(val)).mean()
                choices.append((loss,beta))
            _,beta=min(choices)
            tuning.extend(dict(season=s.season,model=name,beta=b,validation_log_loss=l,selected=b==beta) for l,b in choices)
            data=variants[beta];test=data[data.season==s.season].copy()
            feature_tables.append(test[KEYS+SHORT+RELIABILITY].assign(model=name,beta=beta))
            test['month']=test.date.dt.to_period('M')
            for month,batch in test.groupby('month',sort=True):
                cutoff=month.start_time;train=training_before(data,cutoff)
                assert train.date.max()<cutoff<=batch.date.min()
                p=forecast(train,batch,columns,s)
                part=batch[KEYS+['target']].copy().assign(model=name)
                part[CLASSES]=p;tables.append(part)
                fits.append(dict(season=s.season,model=name,month=str(month),cutoff=str(cutoff.date()),
                    train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch),beta=beta,
                    eta=s.eta,C=s.C,alpha=s.alpha,score_weight=s.score_weight))
            print(s.season,name,beta,flush=True)
    pred=control[KEYS+['target']+[f'monthly_{c}' for c in CLASSES]+MARKET].copy()
    forecasts=pd.concat(tables,ignore_index=True)
    for name in GROUPS:
        part=forecasts[forecasts.model==name][KEYS+['target']+CLASSES].rename(columns={c:f'{name}_{c}' for c in CLASSES})
        pred=pred.merge(part,on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    feat=pd.concat(feature_tables,ignore_index=True)
    counts=feat[feat.model=='reliability'][KEYS+['home_log_history','away_log_history']]
    pred=pred.merge(counts,on=KEYS,validate='one_to_one')
    n=np.expm1(pred[['home_log_history','away_log_history']].min(axis=1)).round()
    pred['history_band']=pd.cut(n,[-1,9,29,np.inf],labels=['<10','10–29','>=30'])
    metrics=summarize(pred)
    for name,frame in [('predictions',pred),('metrics',metrics),('features',feat),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits))]:
        frame.to_csv(out/f'{name}.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=metrics[(metrics.scope=='all') & metrics.model.isin(GROUPS)]
    x=m.delta_monthly.to_numpy();fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].errorbar(x,range(len(m)),xerr=[x-m.ci_low.to_numpy(),m.ci_high.to_numpy()-x],fmt='o',capsize=4)
    axes[0].set_yticks(range(len(m)),m.model);axes[0].axvline(0,color='black',lw=1)
    axes[0].set_xlabel('Log loss difference vs monthly (95% weekly CI)')
    axes[0].set_title('Primary: both; other variants exploratory')
    idx=np.arange(len(m));axes[1].bar(idx-.17,m.delta_draw,width=.34,label='Draw')
    axes[1].bar(idx+.17,m.delta_winner,width=.34,label='Conditional winner')
    axes[1].set_xticks(idx,m.model);axes[1].axhline(0,color='black',lw=1)
    axes[1].set_title('Change in loss components');axes[1].legend()
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    paths=['src/multihorizon_experiment.py','docs/multihorizon_protocol.md','data/enriched_matches.csv',
           'results/monthly_adaptation/predictions.csv','results/dynamic_xg/selection.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='2.7',protocol_commit='1eabef9',run_date='2026-11-22',
        n_matches=len(pred),primary='both_minus_monthly',market_used_in_fit=False,feature_groups=GROUPS,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics[metrics.scope=='all'].to_string(index=False))


if __name__=='__main__':main()
