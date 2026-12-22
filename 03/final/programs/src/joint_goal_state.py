"""One Gaussian attack/defence state with market and quasi-Poisson xG updates."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from advanced_experiment import goal_probabilities
from dynamic_market_state import gaussian_update
from import_lineups import KEYS


def laplace_objective(eta, prior_mean, precision, xg, weight):
    diff = eta-prior_mean
    if np.max(eta)>50:
        return np.inf, np.full_like(eta,np.inf)
    mu = np.exp(eta)
    return .5*diff@precision@diff+weight*np.sum(mu-xg*eta), precision@diff+weight*(mu-xg)


def laplace_xg_update(mean, covariance, design, observed, weight):
    """Laplace approximation in the low-dimensional log-intensity subspace."""
    if weight==0 or len(observed)==0:
        return mean.copy(),covariance.copy(),dict(iterations=0,gradient_max=0.)
    observed = np.asarray(observed,dtype=float)
    if not np.isfinite(observed).all() or (observed<0).any() or weight<0:
        raise ValueError('Invalid quasi-Poisson observations/weight')
    prior = design@mean; cross = covariance@design.T
    eta_covariance = design@cross+np.eye(len(observed))*1e-10
    precision = cho_solve(cho_factor(eta_covariance,lower=True),np.eye(len(observed)))
    eta = prior.copy()
    for iteration in range(50):
        value,gradient = laplace_objective(eta,prior,precision,observed,weight)
        if np.max(np.abs(gradient))<1e-7:
            break
        hessian = precision+np.diag(weight*np.exp(eta))
        step = cho_solve(cho_factor(hessian,lower=True),gradient)
        scale = 1.
        for _ in range(40):
            candidate = eta-scale*step
            candidate_value,_ = laplace_objective(candidate,prior,precision,observed,weight)
            if candidate_value<=value-1e-4*scale*(gradient@step)+1e-12:
                eta = candidate
                break
            scale *= .5
        else:
            raise RuntimeError('Laplace line search failed')
    _,gradient = laplace_objective(eta,prior,precision,observed,weight)
    if np.max(np.abs(gradient))>1e-5:
        raise RuntimeError(f'Laplace did not converge: {np.max(np.abs(gradient))}')
    posterior_eta_cov = cho_solve(cho_factor(precision+np.diag(weight*np.exp(eta)),lower=True),np.eye(len(observed)))
    gain = cross@precision
    posterior_mean = mean+gain@(eta-prior)
    posterior_cov = covariance-gain@cross.T+gain@posterior_eta_cov@gain.T
    return posterior_mean,(posterior_cov+posterior_cov.T)/2,dict(iterations=iteration+1,gradient_max=float(np.max(np.abs(gradient))))


class JointGoalState:
    def __init__(self,process,market_noise,xg_weight):
        self.process=process;self.market_noise=market_noise;self.xg_weight=xg_weight
        self.mean=np.array([np.log(1.5),np.log(1.2),0.,0.])
        self.cov=np.diag(np.array([.15,.15,.10,.10])**2)
        self.teams={};self.date=None;self.market_count=defaultdict(int);self.xg_count=defaultdict(int)
        self.max_gradient=0.;self.max_iterations=0;self.xg_pairs=0;self.market_pairs=0

    def register(self,team):
        if team in self.teams:return
        n=len(self.mean);self.teams[team]=n;self.mean=np.r_[self.mean,0.,0.]
        expanded=np.zeros((n+2,n+2));expanded[:n,:n]=self.cov
        expanded[n,n]=expanded[n+1,n+1]=.35**2;self.cov=expanded

    def advance(self,date):
        days=0 if self.date is None else (date-self.date).days
        if days<0:raise ValueError('Time reversal')
        decay=np.ones(len(self.mean));decay[4:]=2**(-days/730)
        self.mean*=decay;self.cov*=decay[:,None]*decay[None,:]
        diffusion=np.array([.1,.1,.03,.03]+[1.]*(len(self.mean)-4))*self.process
        self.cov+=np.diag(diffusion**2*days/7);self.date=date

    def design(self,home,away,market=False):
        h,a=self.teams[home],self.teams[away]
        design=np.zeros((2,len(self.mean)));design[0,0]=1;design[1,1]=1
        design[0,h]=1;design[0,a+1]=1;design[1,a]=1;design[1,h+1]=1
        if market:design[0,2]=1;design[1,3]=1
        return design

    def predict(self,home,away):
        design=self.design(home,away,True);eta=design@self.mean
        rates=np.exp(eta)
        p=goal_probabilities(*rates)[0]
        return p,eta,design@self.cov@design.T

    def update_day(self,markets,xgs):
        if markets:
            design=np.concatenate([self.design(h,a,True) for h,a,_ in markets])
            observed=np.concatenate([z for _,_,z in markets])
            self.mean,self.cov=gaussian_update(self.mean,self.cov,design,observed,
                                               np.full(len(observed),self.market_noise**2))
            self.market_pairs+=len(markets)
            for h,a,_ in markets:self.market_count[h]+=1;self.market_count[a]+=1
        if xgs and self.xg_weight>0:
            design=np.concatenate([self.design(h,a,False) for h,a,_ in xgs])
            observed=np.concatenate([z for _,_,z in xgs])
            self.mean,self.cov,info=laplace_xg_update(self.mean,self.cov,design,observed,self.xg_weight)
            self.max_gradient=max(self.max_gradient,info['gradient_max']);self.max_iterations=max(self.max_iterations,info['iterations'])
            self.xg_pairs+=len(xgs)
            for h,a,_ in xgs:self.xg_count[h]+=1;self.xg_count[a]+=1


def joint_history(data,process,market_noise,xg_weight,audit=False):
    rows=[];audits=[]
    for league,frame in data.groupby('league',sort=True):
        state=JointGoalState(process,market_noise,xg_weight)
        for date,batch in frame.sort_values(['date','home','away']).groupby('date',sort=True):
            for team in sorted(set(batch.home)|set(batch.away)):state.register(team)
            state.advance(date);markets=[];xgs=[]
            for r in batch.itertuples():
                p,eta,covariance=state.predict(r.home,r.away)
                h,a=state.teams[r.home],state.teams[r.away]
                row={k:getattr(r,k) for k in KEYS}
                row.update({f'state_{c}':v for c,v in zip(['A','D','H'],p)})
                row.update(home_rate=np.exp(eta[0]),away_rate=np.exp(eta[1]),home_rate_log_std=np.sqrt(covariance[0,0]),
                    away_rate_log_std=np.sqrt(covariance[1,1]),home_attack=state.mean[h],home_vulnerability=state.mean[h+1],
                    away_attack=state.mean[a],away_vulnerability=state.mean[a+1],market_home_offset=state.mean[2],market_away_offset=state.mean[3],
                    market_history_min=min(state.market_count[r.home],state.market_count[r.away]),
                    xg_history_min=min(state.xg_count[r.home],state.xg_count[r.away]))
                rows.append(row)
                price=np.array([r.market_log_home_rate,r.market_log_away_rate])
                if r.inverse_valid and np.isfinite(price).all():markets.append((r.home,r.away,price))
                xg=np.array([r.home_xg,r.away_xg])
                if np.isfinite(xg).all():xgs.append((r.home,r.away,xg))
            # All forecasts precede both market and xG assimilation of this date.
            state.update_day(markets,xgs)
        if audit:
            audits.append(dict(league=league,n_teams=len(state.teams),n_market_updates=state.market_pairs,n_xg_updates=state.xg_pairs,
                max_laplace_gradient=state.max_gradient,max_laplace_iterations=state.max_iterations,
                covariance_min_eigenvalue=float(np.linalg.eigvalsh(state.cov).min())))
    return pd.DataFrame(rows),audits
