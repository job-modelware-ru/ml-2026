"""Exact loss decomposition and monthly hierarchical outcome forecasting."""
import json
import numpy as np
import pandas as pd
from dynamic_xg_experiment import build_ratings, COLUMNS
from enriched_features_experiment import all_league_features, load_enriched
from experiment import ROOT, CLASSES
from import_lineups import KEYS, digest
from lineup_strong_experiment import split
from market_gap_experiment import MARKET
from market_residual import encode, individual_loss, interval
from monthly_adaptation import training_before
from transfer_experiment import new_classifier

EXTRA=['expected_total','expected_gap','log_strength_gap']
FEATURES=COLUMNS+EXTRA
GRID=[.01,.1,1.,10.]


def features(data):
    out=data.copy()
    out['expected_total']=out.home_expected_xg+out.away_expected_xg
    out['expected_gap']=(out.home_expected_xg-out.away_expected_xg).abs()
    out['log_strength_gap']=np.abs(np.log(out.home_expected_xg/out.away_expected_xg))
    return out


def compose(draw, home):
    return np.column_stack([(1-draw)*(1-home),draw,(1-draw)*home])


def components(p,y):
    d=p[:,1]
    is_draw=y==1
    draw=-np.where(is_draw,np.log(d),np.log1p(-d))
    conditional=p[:,2]/(p[:,0]+p[:,2])
    winner=np.where(is_draw,0.,-np.where(y==2,np.log(conditional),np.log1p(-conditional)))
    np.testing.assert_allclose(draw+winner,individual_loss(p,y),atol=1e-12)
    return draw,winner


def binary_data(data,kind):
    part=data if kind=='draw' else data[data.target!='D']
    target=(part.target==('D' if kind=='draw' else 'H')).astype(int)
    return part,target


def fit_binary(data,kind,c):
    part,y=binary_data(data,kind)
    return new_classifier(c).fit(part[FEATURES],y)


def select(fit,val,kind):
    part,y=binary_data(val,kind)
    rows=[]
    for c in GRID:
        p=fit_binary(fit,kind,c).predict_proba(part[FEATURES])[:,1]
        loss=-np.where(y,np.log(p),np.log1p(-p)).mean()
        rows.append(dict(kind=kind,C=c,validation_log_loss=loss))
    best=min(rows,key=lambda r:(r['validation_log_loss'],r['C']))['C']
    return best,[dict(r,selected=r['C']==best) for r in rows]


def summarize(pred):
    groups=[('all',pred)]
    for axis in ['league','season','market_confidence']:
        groups.extend((f'{axis}:{value}',g) for value,g in pred.groupby(axis,observed=True))
    rows=[]; decomposition=[]
    for scope,g in groups:
        y=encode(g); weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        base=g[[f'monthly_{c}' for c in CLASSES]].to_numpy()
        market=g[MARKET].to_numpy()
        bd,bw=components(base,y); md,mw=components(market,y)
        for name,delta in [('draw',bd-md),('winner',bw-mw),('total',bd+bw-md-mw)]:
            lo,hi=interval(delta,weeks)
            decomposition.append(dict(scope=scope,component=name,n=len(g),delta_market=delta.mean(),ci_low=lo,ci_high=hi))
        for name in ['monthly','hierarchical','draw_only','winner_only','market']:
            p=market if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            loss=individual_loss(p,y); dl,wl=components(p,y)
            delta=loss-individual_loss(base,y); lo,hi=interval(delta,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),
                accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                draw_brier=((p[:,1]-(y==1))**2).mean(),draw_loss=dl.mean(),winner_loss=wl.mean(),
                delta_monthly=delta.mean(),ci_low=lo,ci_high=hi,
                delta_market=(loss-individual_loss(market,y)).mean()))
    return pd.DataFrame(rows),pd.DataFrame(decomposition)


def main():
    out=ROOT/'results/hierarchical_outcomes'; out.mkdir(parents=True,exist_ok=True)
    team=all_league_features(load_enriched())
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv')
    controls=pd.read_csv(ROOT/'results/monthly_adaptation/predictions.csv',parse_dates=['date'])
    forecasts=[]; tuning=[]; fits=[]
    for setting in settings[settings.selected].itertuples():
        data=features(team.merge(build_ratings(team,setting.eta),on=KEYS,validate='one_to_one'))
        fit,val,test=split(data,setting.season)
        selected={}
        for kind in ['draw','winner']:
            c,rows=select(fit,val,kind); selected[kind]=c
            tuning.extend(dict(season=setting.season,**r) for r in rows)
        test=test.copy(); test['month']=test.date.dt.to_period('M')
        for month,batch in test.groupby('month',sort=True):
            cutoff=month.start_time; train=training_before(data,cutoff)
            assert train.date.max()<cutoff<=batch.date.min()
            probabilities={kind:fit_binary(train,kind,c).predict_proba(batch[FEATURES])[:,1]
                           for kind,c in selected.items()}
            part=batch[KEYS+['target']].copy()
            part['draw_probability']=probabilities['draw']; part['home_conditional']=probabilities['winner']
            part['cutoff']=cutoff
            forecasts.append(part)
            fits.append(dict(season=setting.season,month=str(month),cutoff=str(cutoff.date()),
                train_end=str(train.date.max().date()),n_train=len(train),n_nondraw=int((train.target!='D').sum()),
                n_test=len(batch),C_draw=selected['draw'],C_winner=selected['winner']))
    pred=pd.concat(forecasts,ignore_index=True).merge(controls[KEYS+['target']+[f'monthly_{c}' for c in CLASSES]+MARKET],
        on=KEYS+['target'],validate='one_to_one')
    assert len(pred)==3198
    base=pred[[f'monthly_{c}' for c in CLASSES]].to_numpy()
    home=base[:,2]/(base[:,0]+base[:,2])
    for name,d,h in [('hierarchical',pred.draw_probability,pred.home_conditional),
                     ('draw_only',pred.draw_probability,home),('winner_only',base[:,1],pred.home_conditional)]:
        p=compose(d,h)
        assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
        pred[[f'{name}_{c}' for c in CLASSES]]=p
    pred['market_confidence']=pd.cut(pred[MARKET].max(axis=1),[0,.5,.7,1.01],right=False,labels=['<0.5','0.5–0.7','>=0.7'])
    metrics,decomposition=summarize(pred)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    dec=decomposition[decomposition.scope=='all'].set_index('component')
    axes[0].bar(['Draw','Conditional winner'],dec.loc[['draw','winner'],'delta_market'],color=['#43aa8b','#277da1'])
    axes[0].set_ylabel('Contribution to log loss gap vs market')
    axes[0].set_title('Exact decomposition of remaining gap')
    m=metrics[(metrics.scope=='all') & metrics.model.isin(['hierarchical','draw_only','winner_only'])]
    x=m.delta_monthly.to_numpy()
    axes[1].errorbar(x,range(len(m)),xerr=[x-m.ci_low.to_numpy(),m.ci_high.to_numpy()-x],fmt='o',capsize=4)
    axes[1].set_yticks(range(len(m)),m.model)
    axes[1].axvline(0,color='black',lw=1)
    axes[1].set_xlabel('Log loss difference vs monthly; 95% weekly interval')
    axes[1].set_title('Architecture and component replacements')
    fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=180); plt.close(fig)
    for name,frame in [('predictions',pred),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(fits)),
                       ('metrics',metrics),('decomposition',decomposition)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    paths=['src/hierarchical_outcomes.py','docs/hierarchical_outcomes_protocol.md','data/enriched_matches.csv',
           'results/monthly_adaptation/predictions.csv','results/dynamic_xg/selection.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='2.6',protocol_commit='deb63b9',run_date='2026-11-22',
        primary='hierarchical_minus_monthly',n_matches=len(pred),features=FEATURES,market_used_in_fit=False,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics[metrics.scope=='all'].to_string(index=False))
    print(decomposition[decomposition.scope=='all'].to_string(index=False))


if __name__=='__main__':main()
