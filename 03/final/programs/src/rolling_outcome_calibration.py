"""Monthly causal calibration of draw mass and conditional winner strength."""
import json
from itertools import product
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,softmax,logsumexp
from experiment import ROOT,CLASSES
from import_lineups import KEYS,digest
from categorical_boosting import NUMERIC
from multihorizon_experiment import forecast
from joint_goal_experiment import load_data
from predictive_goal_experiment import moments
from market_closing_history import CLOSING
from market_residual import MARKET,encode,individual_loss,interval
from market_distillation import kl

GRID=[dict(family='temperature',market_weight=a,penalty=l) for a,l in product([0.,.5,1.],[0.,.01,.1])]
GRID += [dict(family='structured',market_weight=a,penalty=l) for a,l in product([0.,.5,1.],[.001,.01,.1,1.])]


def structured_objective(theta,p,target,penalty):
    slope,draw_shift,home_shift=theta
    d=np.log(p[:,1]/(p[:,0]+p[:,2]));w=np.log(p[:,2]/p[:,0])
    zd=d+draw_shift;zw=slope*w+home_shift
    qd=target[:,1];qh=target[:,2];non=1-qd
    value=np.mean(np.logaddexp(0,zd)-qd*zd+non*np.logaddexp(0,zw)-qh*zw)
    ew=non*expit(zw)-qh
    gradient=np.array([np.mean(ew*w),np.mean(expit(zd)-qd),np.mean(ew)])
    delta=theta-np.array([1.,0.,0.])
    return value+.5*penalty*(delta@delta),gradient+penalty*delta


def temperature_objective(theta,p,target,penalty):
    t=np.exp(theta[0]);z=np.log(p)/t;lp=z-logsumexp(z,axis=1,keepdims=True);prob=np.exp(lp)
    value=-(target*lp).sum()/len(p)+.5*penalty*theta[0]**2
    gradient=np.mean(np.sum((prob-target)*(-z),axis=1))+penalty*theta[0]
    return value,np.array([gradient])


def fit(train,config):
    p=train[['raw_A','raw_D','raw_H']].to_numpy()
    target=config['market_weight']*train[CLOSING].to_numpy()+(1-config['market_weight'])*np.eye(3)[encode(train)]
    if config['family']=='temperature':
        fun=temperature_objective;start=np.array([0.]);bounds=[(np.log(.7),np.log(1.4))]
    else:
        fun=structured_objective;start=np.array([1.,0.,0.]);bounds=[(.5,2.),(-.5,.5),(-.5,.5)]
    result=minimize(fun,start,args=(p,target,config['penalty']),jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':500,'ftol':1e-12,'gtol':1e-8})
    if not result.success:raise RuntimeError(result.message)
    return dict(family=config['family'],parameters=result.x.tolist())


def predict(model,p):
    if model['family']=='identity':return p.copy()
    if model['family']=='temperature':return softmax(np.log(p)/np.exp(model['parameters'][0]),axis=1)
    slope,draw_shift,home_shift=model['parameters']
    draw=expit(np.log(p[:,1]/(p[:,0]+p[:,2]))+draw_shift)
    home=expit(slope*np.log(p[:,2]/p[:,0])+home_shift)
    return np.column_stack([(1-draw)*(1-home),draw,(1-draw)*home])


def backbone():
    out=ROOT/'results/rolling_calibration';out.mkdir(parents=True,exist_ok=True)
    saved=out/'backbone_2020.csv'
    if saved.exists():early=pd.read_csv(saved,parse_dates=['date'])
    else:
        features=pd.read_csv(ROOT/'results/expanded_market_teacher/features.csv',parse_dates=['date'])
        scores=pd.read_csv(ROOT/'data/enriched_matches.csv',parse_dates=['date'])
        features=features.merge(scores[KEYS+['home_goals','away_goals']],on=KEYS,validate='one_to_one').sort_values(['date','league','home','away'])
        test=features[features.season=='2020-2021'];output=[];fits=[]
        for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
            cutoff=month.start_time;train=features[features.date<cutoff]
            p=forecast(train,batch,NUMERIC,SimpleNamespace(C=.01,alpha=1.,score_weight=.5))
            row=batch[KEYS].copy();row[['backbone_A','backbone_D','backbone_H']]=p;output.append(row)
            fits.append(dict(cutoff=str(cutoff.date()),train_end=str(train.date.max().date()),n_train=len(train),n_test=len(batch)))
        early=pd.concat(output,ignore_index=True);assert len(early)==1066
        early.to_csv(saved,index=False);pd.DataFrame(fits).to_csv(out/'backbone_2020_fits.csv',index=False)
    current=pd.read_csv(ROOT/'results/dynamic_market/backbone_predictions.csv',parse_dates=['date'])
    return pd.concat([early,current],ignore_index=True)


def raw_frame(data,base,setting):
    old=setting['policies']['context'];fields=['process','market_noise','xg_weight','conversion_std','venue_std','goal_weight']
    m=moments(data,{k:old[k] for k in fields})
    frame=data.merge(m[KEYS+['point_A','point_D','point_H']],on=KEYS,validate='one_to_one')
    frame=frame[frame.season>'2019-2020'].merge(base,on=KEYS,validate='one_to_one')
    price=pd.read_csv(ROOT/'data/market_state_history.csv',parse_dates=['date'])
    frame=frame.merge(price[KEYS+CLOSING],on=KEYS,validate='one_to_one')
    p=(1-old['weight'])*frame[['backbone_A','backbone_D','backbone_H']].to_numpy()+old['weight']*frame[['point_A','point_D','point_H']].to_numpy()
    frame[['raw_A','raw_D','raw_H']]=p
    return frame.sort_values(['date','league','home','away']).reset_index(drop=True)


def rolling(frame,season,config,log,phase):
    test=frame[frame.season==season];output=[]
    for month,batch in test.groupby(test.date.dt.to_period('M'),sort=True):
        cutoff=month.start_time;train=frame[frame.date<cutoff]
        assert train.date.max()<cutoff<=batch.date.min()
        model=fit(train,config);p=predict(model,batch[['raw_A','raw_D','raw_H']].to_numpy())
        output.append(pd.DataFrame(p,index=batch.index,columns=['A','D','H']))
        log.append(dict(season=season,phase=phase,cutoff=str(cutoff.date()),train_end=str(train.date.max().date()),n_train=len(train),
                        n_test=len(batch),**config,parameters=json.dumps(model['parameters'])))
    return pd.concat(output).sort_index().to_numpy()


def main():
    out=ROOT/'results/rolling_calibration';out.mkdir(parents=True,exist_ok=True)
    data=load_data();base=backbone();settings=json.loads((ROOT/'results/context_goal_state/selection.json').read_text())
    selections=[];tuning=[];logs=[];outputs=[];validations=[]
    for setting in settings:
        season=setting['season'];previous=setting['validation_season'];frame=raw_frame(data,base,setting)
        val=frame[frame.season==previous];test=frame[frame.season==season]
        v8s=next(s for s in json.loads((ROOT/'results/predictive_goal/selection.json').read_text()) if s['season']==season)
        assert v8s['selection']['scale']==0 and v8s['selection']['weight']==setting['policies']['context']['weight']
        v8model=dict(family='temperature',parameters=[float(np.log(v8s['selection']['temperature']))])
        choices=[dict(family='v8_fallback',validation_log_loss=float(individual_loss(predict(v8model,val[['raw_A','raw_D','raw_H']].to_numpy()),encode(val)).mean())),
                 dict(family='identity',validation_log_loss=float(individual_loss(val[['raw_A','raw_D','raw_H']].to_numpy(),encode(val)).mean()))]
        predictions=[]
        for config in GRID:
            p=rolling(frame,previous,config,logs,'validation')
            predictions.append(p);choices.append(dict(**config,validation_log_loss=float(individual_loss(p,encode(val)).mean())))
        index=min(range(len(choices)),key=lambda i:choices[i]['validation_log_loss']);choice=choices[index]
        for i,row in enumerate(choices):tuning.append(dict(season=season,candidate=i,selected=i==index,**row))
        selections.append(dict(season=season,validation_end=str(val.date.max().date()),selection=choice,state_selection=setting))
        if index==0:
            p=predict(v8model,test[['raw_A','raw_D','raw_H']].to_numpy());pv=predict(v8model,val[['raw_A','raw_D','raw_H']].to_numpy())
        elif index==1:p=test[['raw_A','raw_D','raw_H']].to_numpy();pv=val[['raw_A','raw_D','raw_H']].to_numpy()
        else:p=rolling(frame,season,GRID[index-2],logs,'test');pv=predictions[index-2]
        part=test[KEYS+['target']+MARKET+['raw_A','raw_D','raw_H']].copy();part[['calibrated_A','calibrated_D','calibrated_H']]=p
        part[['v8_A','v8_D','v8_H']]=predict(v8model,test[['raw_A','raw_D','raw_H']].to_numpy());outputs.append(part)
        vpart=val[KEYS+['target']].copy().assign(test_season=season);vpart[['calibrated_A','calibrated_D','calibrated_H']]=pv;validations.append(vpart)
        print('rolling calibration selected',season,choice,flush=True)
    pred=pd.concat(outputs,ignore_index=True);assert len(pred)==3198;metrics=[]
    for scope,g in [('all',pred),*[(f'season:{s}',g) for s,g in pred.groupby('season')],*[(f'league:{s}',g) for s,g in pred.groupby('league')]]:
        y=encode(g);q=g[MARKET].to_numpy();weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        controls={name:individual_loss(g[[f'{name}_{c}' for c in CLASSES]].to_numpy(),y) for name in ['raw','v8']}
        for name in ['calibrated','raw','v8','market']:
            p=q if name=='market' else g[[f'{name}_{c}' for c in CLASSES]].to_numpy()
            assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1)
            loss=individual_loss(p,y);dm=loss-individual_loss(q,y);lo,hi=interval(dm,weeks)
            row=dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),brier=((p-np.eye(3)[y])**2).sum(1).mean(),kl_market=kl(q,p).mean(),delta_market=dm.mean(),market_low=lo,market_high=hi)
            for control,cl in controls.items():
                delta=loss-cl;l,h=interval(delta,weeks);row.update({f'delta_{control}':delta.mean(),f'{control}_low':l,f'{control}_high':h})
            metrics.append(row)
    for name,table in [('predictions',pred),('metrics',pd.DataFrame(metrics)),('tuning',pd.DataFrame(tuning)),('fits',pd.DataFrame(logs)),('validation_predictions',pd.concat(validations,ignore_index=True))]:table.to_csv(out/f'{name}.csv',index=False)
    (out/'selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    paths=['src/rolling_outcome_calibration.py','docs/rolling_calibration_protocol.md','data/enriched_matches.csv','data/market_state_history.csv',
           'results/predictive_goal/selection.json','results/context_goal_state/selection.json','results/rolling_calibration/backbone_2020.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='8.1',protocol_commit='1618342',n_matches=len(pred),primary_model='calibrated',current_fixture_prices_used=False,
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(pd.DataFrame(metrics).query("scope=='all'").to_string(index=False))


if __name__=='__main__':main()
