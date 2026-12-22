"""Separate chance creation, team goal residuals and venue effects."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from joint_goal_state import JointGoalState
from dynamic_market_state import gaussian_update
from import_lineups import KEYS


def weighted_laplace(mean,covariance,design,observed,weights):
    observed=np.asarray(observed,float);weights=np.asarray(weights,float)
    if len(observed)==0:return mean.copy(),covariance.copy(),dict(iterations=0,residual=0.)
    if (weights<=0).any() or not np.isfinite(observed).all() or (observed<0).any():
        raise ValueError('Invalid weighted observations')
    cross=covariance@design.T;gram=design@cross;prior=design@mean
    coef=np.zeros(len(observed))
    def cost(a):
        eta=prior+gram@a
        if eta.max()>50:return np.inf
        return .5*a@gram@a+np.sum(weights*(np.exp(eta)-observed*eta))
    for iteration in range(60):
        eta=prior+gram@coef;mu=np.exp(eta)
        residual=coef+weights*(mu-observed)
        if np.max(np.abs(residual))<1e-7:break
        system=gram+np.diag(1/(weights*mu))
        target=eta-prior+(observed-mu)/mu
        proposed=cho_solve(cho_factor(system,lower=True),target)
        direction=proposed-coef;derivative=(gram@residual)@direction
        value=cost(coef);scale=1.
        for _ in range(40):
            candidate=coef+scale*direction
            if cost(candidate)<=value+1e-4*scale*derivative+1e-12:
                coef=candidate;break
            scale*=.5
        else:raise RuntimeError('Weighted Laplace line search failed')
    eta=prior+gram@coef;mu=np.exp(eta)
    residual=float(np.max(np.abs(coef+weights*(mu-observed))))
    if residual>1e-5:raise RuntimeError(f'Weighted Laplace failed: {residual}')
    system=gram+np.diag(1/(weights*mu))
    posterior=mean+cross@coef
    cov=covariance-cross@cho_solve(cho_factor(system,lower=True),cross.T)
    return posterior,(cov+cov.T)/2,dict(iterations=iteration+1,residual=residual)


class ContextGoalState(JointGoalState):
    def __init__(self,process,market_noise,xg_weight,conversion_std,venue_std,goal_weight):
        super().__init__(process,market_noise,xg_weight)
        self.conversion_std=conversion_std;self.venue_std=venue_std;self.goal_weight=goal_weight
        self.goal_pairs=0

    def register(self,team):
        if team in self.teams:return
        n=len(self.mean);self.teams[team]=n;self.mean=np.r_[self.mean,np.zeros(6)]
        extended=np.zeros((n+6,n+6));extended[:n,:n]=self.cov
        extended[n:,n:]=np.diag(np.array([.35,.35,self.conversion_std,self.conversion_std,self.venue_std,self.venue_std])**2)
        self.cov=extended

    def advance(self,date):
        days=0 if self.date is None else (date-self.date).days
        if days<0:raise ValueError('Time reversal')
        decay=np.ones(len(self.mean));decay[4:]=2**(-days/730)
        self.mean*=decay;self.cov*=decay[:,None]*decay[None,:]
        diffusion=[.1,.1,.03,.03]
        for _ in self.teams:
            diffusion.extend([1.,1.,.05 if self.conversion_std>0 else 0.,.05 if self.conversion_std>0 else 0.,
                              .02 if self.venue_std>0 else 0.,.02 if self.venue_std>0 else 0.])
        self.cov+=np.diag((np.array(diffusion)*self.process)**2*days/7);self.date=date

    def design(self,home,away,market=False):
        h,a=self.teams[home],self.teams[away];design=np.zeros((2,len(self.mean)))
        design[0,0]=1;design[1,1]=1;design[0,h]=1;design[0,a+1]=1;design[1,a]=1;design[1,h+1]=1
        design[0,h+4]=.5;design[0,a+5]=-.5;design[1,a+4]=-.5;design[1,h+5]=.5
        if market:
            design[0,2]=1;design[1,3]=1
            design[0,h+2]=1;design[0,a+3]=1;design[1,a+2]=1;design[1,h+3]=1
        return design

    def update_day(self,markets,xgs,goals):
        if markets:
            design=np.concatenate([self.design(h,a,True) for h,a,_ in markets])
            observed=np.concatenate([z for _,_,z in markets])
            self.mean,self.cov=gaussian_update(self.mean,self.cov,design,observed,np.full(len(observed),self.market_noise**2))
            self.market_pairs+=len(markets)
            for h,a,_ in markets:self.market_count[h]+=1;self.market_count[a]+=1
        designs=[];values=[];weights=[]
        for observations,weight,is_goal in [(xgs,self.xg_weight,False),(goals,self.goal_weight,True)]:
            if weight<=0:continue
            for h,a,value in observations:
                designs.append(self.design(h,a,is_goal));values.extend(value);weights.extend([weight,weight])
        if designs:
            self.mean,self.cov,info=weighted_laplace(self.mean,self.cov,np.concatenate(designs),np.array(values),np.array(weights))
            self.max_gradient=max(self.max_gradient,info['residual']);self.max_iterations=max(self.max_iterations,info['iterations'])
        if self.xg_weight>0:
            self.xg_pairs+=len(xgs)
            for h,a,_ in xgs:self.xg_count[h]+=1;self.xg_count[a]+=1
        if self.goal_weight>0:self.goal_pairs+=len(goals)


def context_history(data,process,market_noise,xg_weight,conversion_std,venue_std,goal_weight,audit=False):
    rows=[];audits=[]
    for league,frame in data.groupby('league',sort=True):
        state=ContextGoalState(process,market_noise,xg_weight,conversion_std,venue_std,goal_weight)
        for date,batch in frame.sort_values(['date','home','away']).groupby('date',sort=True):
            for team in sorted(set(batch.home)|set(batch.away)):state.register(team)
            state.advance(date);markets=[];xgs=[];goals=[]
            for r in batch.itertuples():
                p,eta,cov=state.predict(r.home,r.away)
                row={k:getattr(r,k) for k in KEYS};row.update({f'state_{c}':v for c,v in zip(['A','D','H'],p)})
                for side,team in [('home',r.home),('away',r.away)]:
                    start=state.teams[team]
                    for offset,name in enumerate(['attack','vulnerability','goal_attack','goal_vulnerability','venue_attack','venue_vulnerability']):
                        row[f'{side}_{name}']=state.mean[start+offset]
                row.update(home_rate=np.exp(eta[0]),away_rate=np.exp(eta[1]),home_rate_log_std=np.sqrt(max(cov[0,0],0)),
                           away_rate_log_std=np.sqrt(max(cov[1,1],0)),history_min=min(state.market_count[r.home],state.market_count[r.away]))
                rows.append(row)
                market=np.array([r.market_log_home_rate,r.market_log_away_rate])
                if r.inverse_valid and np.isfinite(market).all():markets.append((r.home,r.away,market))
                xg=np.array([r.home_xg,r.away_xg]);goal=np.array([r.home_goals,r.away_goals])
                if np.isfinite(xg).all():xgs.append((r.home,r.away,xg))
                if np.isfinite(goal).all():goals.append((r.home,r.away,goal))
            state.update_day(markets,xgs,goals)
        if audit:
            audits.append(dict(league=league,n_teams=len(state.teams),n_market_updates=state.market_pairs,n_xg_updates=state.xg_pairs,
                n_goal_updates=state.goal_pairs,max_map_residual=state.max_gradient,max_map_iterations=state.max_iterations,
                covariance_min_eigenvalue=float(np.linalg.eigvalsh(state.cov).min())))
    return pd.DataFrame(rows),audits
