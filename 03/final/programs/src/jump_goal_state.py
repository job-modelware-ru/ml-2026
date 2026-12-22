"""Moment-matched jump/diffusion conditioning of the shared country goal state."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit
from division_market_state import DivisionState
from import_lineups import KEYS


def condition(mean,covariance,design,observed,variance):
    cross=covariance@design.T;system=design@cross+np.diag(variance)
    factor=cho_factor(system,lower=True);innovation=observed-design@mean;solved=cho_solve(factor,innovation)
    gain=cho_solve(factor,cross.T).T
    posterior=mean+gain@innovation;cov=covariance-gain@cross.T
    quadratic=float(innovation@solved)
    likelihood=-.5*(len(observed)*np.log(2*np.pi)+2*np.log(np.diag(factor[0])).sum()+quadratic)
    return posterior,(cov+cov.T)/2,float(likelihood),quadratic/len(observed)


def mixture_update(mean,covariance,design,observed,variance,jump_variance,hazard):
    if not 0<hazard<1:raise ValueError('Mixture hazard must be inside (0,1)')
    m0,c0,l0,nis=condition(mean,covariance,design,observed,variance)
    m1,c1,l1,_=condition(mean,covariance+np.diag(jump_variance),design,observed,variance)
    weight=float(expit(np.log(hazard)-np.log1p(-hazard)+l1-l0))
    delta=m1-m0;m=(1-weight)*m0+weight*m1
    cov=(1-weight)*c0+weight*c1+weight*(1-weight)*np.outer(delta,delta)
    if not np.isfinite(m).all() or not np.isfinite(cov).all():raise RuntimeError('Nonfinite mixture')
    return m,(cov+cov.T)/2,dict(posterior_jump_probability=weight,log_bayes_factor=l1-l0,normalized_innovation=nis)


class JumpGoalState(DivisionState):
    def __init__(self,division_gap,jump_std,hazard,family,**config):
        super().__init__(division_gap,**config)
        if family not in ['mixture','diffuse','identity']:raise ValueError(family)
        self.jump_std=jump_std;self.hazard=hazard;self.family=family;self.trace=[]

    def update_day(self,markets,xgs,goals):
        if not markets or self.jump_std==0 or self.family=='identity':return super().update_day(markets,xgs,goals)
        active={h for h,_,_,_,_ in markets}|{a for _,a,_,_,_ in markets}
        jump=np.zeros(len(self.mean))
        for team in active:
            start=self.teams[team];jump[start:start+2]=self.jump_std**2
        design=np.concatenate([self.design(h,a,True,d) for h,a,_,d,_ in markets]);observed=np.concatenate([z for _,_,z,_,_ in markets])
        variance=np.concatenate([np.full(2,(self.market_noise*factor)**2) for _,_,_,_,factor in markets])
        if self.family=='mixture':self.mean,self.cov,info=mixture_update(self.mean,self.cov,design,observed,variance,jump,self.hazard)
        else:
            self.mean,self.cov,likelihood,nis=condition(self.mean,self.cov+np.diag(self.hazard*jump),design,observed,variance)
            info=dict(posterior_jump_probability=np.nan,log_bayes_factor=np.nan,normalized_innovation=nis)
        self.trace.append(dict(date=str(self.date.date()),n_markets=len(markets),n_active_teams=len(active),**info))
        self.market_pairs+=len(markets)
        for h,a,_,division,_ in markets:
            self.market_count[h]+=1;self.market_count[a]+=1
            counts=self.top_count if division==1 else self.lower_count;counts[h]+=1;counts[a]+=1
        super().update_day([],xgs,goals)


def jump_history(data,config,variant,jump_std,hazard,family):
    data=data if variant['include_lower'] else data[data.division==1];rows=[];audits=[];traces=[]
    for league,frame in data.groupby('league',sort=True):
        state=JumpGoalState(variant['division_gap'],jump_std,hazard,family,**config)
        for date,batch in frame.sort_values(['date','division','home','away']).groupby('date',sort=True):
            participants={(r.home,int(r.division)) for r in batch.itertuples()}|{(r.away,int(r.division)) for r in batch.itertuples()}
            for team,division in sorted(participants):state.register(team,division,date)
            state.advance(date);markets=[];xgs=[];goals=[]
            for r in batch.itertuples():
                if r.focal:
                    p,eta,_=state.predict(r.home,r.away,int(r.division));row={k:getattr(r,k) for k in KEYS}
                    row.update({f'state_{c}':v for c,v in zip(['A','D','H'],p)});row.update(home_rate=np.exp(eta[0]),away_rate=np.exp(eta[1]));rows.append(row)
                value=np.array([r.market_log_home_rate,r.market_log_away_rate])
                if r.inverse_valid and np.isfinite(value).all():markets.append((r.home,r.away,value,int(r.division),r.market_noise_multiplier))
                value=np.array([r.home_xg,r.away_xg])
                if np.isfinite(value).all():xgs.append((r.home,r.away,value,int(r.division)))
                value=np.array([r.home_goals,r.away_goals])
                if np.isfinite(value).all():goals.append((r.home,r.away,value,int(r.division)))
            state.update_day(markets,xgs,goals)
        weights=np.array([r['posterior_jump_probability'] for r in state.trace]);weights=weights[np.isfinite(weights)]
        audits.append(dict(league=league,n_teams=len(state.teams),n_market_updates=state.market_pairs,n_xg_updates=state.xg_pairs,n_goal_updates=state.goal_pairs,
            max_map_residual=state.max_gradient,max_map_iterations=state.max_iterations,covariance_min_eigenvalue=float(np.linalg.eigvalsh(state.cov).min()),
            mean_posterior_jump_probability=float(weights.mean()) if len(weights) else None,n_high_probability_days=int((weights>.5).sum())))
        traces.extend(dict(league=league,**r) for r in state.trace)
    return pd.DataFrame(rows),audits,pd.DataFrame(traces)
