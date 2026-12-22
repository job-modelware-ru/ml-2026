"""Frozen-classifier calibration under cross-league shift; protocol v0.6."""
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from experiment import ROOT,CLASSES
from transfer_experiment import CONFIG,new_classifier
from multileague_service import league_features
from advanced_experiment import probabilities,temperature_scale,reliability
from draw_experiment import evaluate,decisions

def fit_temperature(y,p):
    return float(minimize_scalar(lambda t:log_loss(y,temperature_scale(p,t),labels=CLASSES),bounds=(.25,4.),method='bounded').x)

def main():
    out=ROOT/'results/transfer_calibration'
    out.mkdir(parents=True,exist_ok=True)
    source=league_features('epl')
    selection=pd.read_csv(ROOT/'results/transfer/selections.csv')
    scores,predictions,params,bins=[],[],[],[]
    for season in CONFIG['test_seasons']:
        previous=sorted(source.season.unique())[sorted(source.season.unique()).index(season)-1]
        fit=source[source.season<previous]
        val=source[source.season==previous]
        for group,columns in CONFIG['groups'].items():
            c=float(selection[(selection.test_season==season)&(selection['group']==group)].iloc[0].C)
            model=new_classifier(c).fit(fit[columns],fit.target)
            source_t=fit_temperature(val.target,probabilities(model,val[columns]))
            for league in ['bundesliga','laliga']:
                data=league_features(league)
                local=data[data.season==previous]
                test=data[data.season==season]
                assert fit.date.max()<val.date.min()
                assert fit.date.max()<local.date.min()
                assert max(val.date.max(),local.date.max())<test.date.min()
                local_t=fit_temperature(local.target,probabilities(model,local[columns]))
                raw=probabilities(model,test[columns])
                for name,t in [('raw',1.),('source_temperature',source_t),('local_temperature',local_t)]:
                    p=temperature_scale(raw,t)
                    np.testing.assert_array_equal(p.argmax(axis=1),raw.argmax(axis=1))
                    rel,ece=reliability(test.target,p)
                    rel=rel.assign(league=league,season=season,group=group,model=name)
                    bins.append(rel)
                    scores.append({'league':league,'season':season,'group':group,'model':name,'n_test':len(test),'ece_macro':ece,**evaluate(test.target,p,decisions(p))})
                    frame=test[['season','date','home','away','target']].copy()
                    frame['date']=frame.date.dt.strftime('%Y-%m-%d')
                    frame=frame.assign(league=league,group=group,model=name)
                    frame[CLASSES]=p
                    predictions.append(frame)
                params.append({'league':league,'season':season,'group':group,'C':c,'source_temperature':source_t,'local_temperature':local_t,'n_fit':len(fit),'n_source_calibration':len(val),'n_local_calibration':len(local),'fit_max_date':str(fit.date.max().date()),'source_calibration_min_date':str(val.date.min().date()),'source_calibration_max_date':str(val.date.max().date()),'local_calibration_min_date':str(local.date.min().date()),'local_calibration_max_date':str(local.date.max().date()),'test_min_date':str(test.date.min().date())})
    score=pd.DataFrame(scores)
    pred=pd.concat(predictions,ignore_index=True)
    rel=pd.concat(bins,ignore_index=True)
    summary=score.groupby(['league','group','model']).mean(numeric_only=True).reset_index()
    intervals=[]
    rng=np.random.default_rng(42)
    keys=['season','date','home','away','target']
    for (league,group),g in pred.groupby(['league','group']):
        raw=g[g.model=='raw'].set_index(keys).sort_index()
        y=np.array([CLASSES.index(c) for c in raw.index.get_level_values('target')])
        weeks=pd.to_datetime(raw.index.get_level_values('date')).to_period('W').astype(str)
        blocks=[np.flatnonzero(weeks==w) for w in sorted(set(weeks))]
        for name in ['source_temperature','local_temperature']:
            candidate=g[g.model==name].set_index(keys).reindex(raw.index)
            delta=np.log(raw[CLASSES].to_numpy()[np.arange(len(y)),y])-np.log(candidate[CLASSES].to_numpy()[np.arange(len(y)),y])
            estimates=[delta[np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])].mean() for _ in range(1000)]
            low,high=np.quantile(estimates,[.025,.975])
            intervals.append({'league':league,'group':group,'model':name,'delta_log_loss':delta.mean(),'ci95_low':low,'ci95_high':high})
    for name,frame in [('metrics',score),('summary',summary),('predictions',pred),('parameters',pd.DataFrame(params)),('reliability',rel),('comparisons',pd.DataFrame(intervals))]:frame.to_csv(out/(name+'.csv'),index=False)
    from model_registry import provenance
    metadata={'protocol':'0.6','run_date':'2026-10-11','evaluations':len(score),'prediction_rows':len(pred),'distinct_fixtures':len(pred[keys+['league']].drop_duplicates()),'provenance':provenance(),'code_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ROOT/'docs/transfer_calibration_protocol.md').read_bytes()).hexdigest(),'bootstrap_repeats':1000,'seed':42,'temperature_bounds':[.25,4.],'limitations':['Previously inspected target evaluation seasons.','Source validation shared for C selection and temperature.','No classifier refit after calibration.','Local calibration uses labeled target history.','Multiple comparisons without correction.']}
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for row,league in enumerate(['bundesliga','laliga']):
        for col,label in enumerate(CLASSES):
            ax=axes[row,col]
            for name in ['raw','source_temperature','local_temperature']:
                g=rel[(rel.league==league)&(rel['group']=='form')&(rel['class']==label)&(rel.model==name)]
                points=g.groupby('bin').apply(lambda x:pd.Series({'p':np.average(x.mean_probability,weights=x.n),'y':np.average(x.observed_frequency,weights=x.n)}),include_groups=False)
                ax.plot(points.p,points.y,'o-',label=name)
            ax.plot([0,1],[0,1],'k--',alpha=.5)
            ax.set_title(f'{league}: {label}')
            ax.set_xlabel('Mean predicted probability')
            ax.set_ylabel('Observed frequency')
    axes[0,0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/'reliability_form.png',dpi=150)
    print(summary[['league','group','model','log_loss','brier','ece_macro']].to_string(index=False))
    print(pd.DataFrame(intervals).to_string(index=False))

if __name__=='__main__':main()
