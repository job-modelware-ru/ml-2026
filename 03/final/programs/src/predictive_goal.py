"""Gaussian log-rate marginalisation without changing the contextual filter."""
import numpy as np
import pandas as pd
from advanced_experiment import goal_probabilities
from context_goal_state import ContextGoalState
from import_lineups import KEYS


def collect_moments(data,config):
    rows=[]
    for _,frame in data.groupby('league',sort=True):
        state=ContextGoalState(**config)
        for date,batch in frame.sort_values(['date','home','away']).groupby('date',sort=True):
            for team in sorted(set(batch.home)|set(batch.away)):state.register(team)
            state.advance(date);markets=[];xgs=[];goals=[]
            for r in batch.itertuples():
                p,mean,cov=state.predict(r.home,r.away)
                row={k:getattr(r,k) for k in KEYS}
                row.update(log_home_rate=mean[0],log_away_rate=mean[1],cov_hh=cov[0,0],cov_ha=cov[0,1],cov_aa=cov[1,1])
                row.update({f'point_{c}':v for c,v in zip(['A','D','H'],p)});rows.append(row)
                market=np.array([r.market_log_home_rate,r.market_log_away_rate])
                if r.inverse_valid and np.isfinite(market).all():markets.append((r.home,r.away,market))
                xg=np.array([r.home_xg,r.away_xg]);goal=np.array([r.home_goals,r.away_goals])
                if np.isfinite(xg).all():xgs.append((r.home,r.away,xg))
                if np.isfinite(goal).all():goals.append((r.home,r.away,goal))
            state.update_day(markets,xgs,goals)
    return pd.DataFrame(rows)


def integrate_rates(mean,covariance,degree=9):
    mean=np.asarray(mean,float);covariance=np.asarray(covariance,float)
    eig,vectors=np.linalg.eigh((covariance+covariance.swapaxes(1,2))/2)
    if eig.min() < -1e-8:raise ValueError('Invalid log-rate covariance')
    root=np.einsum('nik,nk,njk->nij',vectors,np.sqrt(np.maximum(eig,0)),vectors)
    nodes,weights=np.polynomial.hermite.hermgauss(degree)
    points=np.array([[x,y] for x in nodes for y in nodes])*np.sqrt(2)
    w=np.array([x*y for x in weights for y in weights])/np.pi
    z=mean[:,None,:]+np.einsum('pk,nik->npi',points,root)
    rates=np.exp(z);p=goal_probabilities(rates[:,:,0].ravel(),rates[:,:,1].ravel()).reshape(len(mean),len(w),3)
    result=np.einsum('p,npc->nc',w,p)
    if not(np.isfinite(result).all() and (result>0).all() and np.allclose(result.sum(1),1)):raise ValueError('Invalid integrated probabilities')
    return result


def distribution(moments,scale,add_noise,market_noise,degree=9):
    mean=moments[['log_home_rate','log_away_rate']].to_numpy()
    if scale==0:return goal_probabilities(np.exp(mean[:,0]),np.exp(mean[:,1]))
    covariance=np.zeros((len(mean),2,2))
    covariance[:,0,0]=moments.cov_hh;covariance[:,1,1]=moments.cov_aa
    covariance[:,0,1]=covariance[:,1,0]=moments.cov_ha
    if add_noise:covariance+=np.eye(2)[None,:,:]*market_noise**2
    return integrate_rates(mean,covariance*scale,degree)
