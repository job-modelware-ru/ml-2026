"""Shared country state with club continuity and a separate lower-division pace."""
from collections import defaultdict
import numpy as np
import pandas as pd
from advanced_experiment import goal_probabilities
from context_goal_state import ContextGoalState,weighted_laplace
from dynamic_market_state import gaussian_update
from import_lineups import KEYS


class DivisionState(ContextGoalState):
    def __init__(self,division_gap,**config):
        super().__init__(**config);self.division_gap=division_gap
        n=len(self.mean);self.mean=np.r_[self.mean,0.,0.]
        cov=np.zeros((n+2,n+2));cov[:n,:n]=self.cov;cov[n,n]=cov[n+1,n+1]=.2**2;self.cov=cov
        self.divisions={};self.transitions=[];self.top_count=defaultdict(int);self.lower_count=defaultdict(int)

    def register(self,team,division=1,date=None):
        if team not in self.teams:
            super().register(team)
            if division==2:
                start=self.teams[team];self.mean[start]=-self.division_gap/2;self.mean[start+1]=self.division_gap/2
        elif self.divisions[team]!=division:
            self.transitions.append(dict(date=str(date.date()) if date is not None else None,team=team,
                previous_division=self.divisions[team],division=division,prior_top_prices=self.top_count[team],prior_lower_prices=self.lower_count[team]))
        self.divisions[team]=division

    def advance(self,date):
        days=0 if self.date is None else (date-self.date).days
        if days<0:raise ValueError('Time reversal')
        decay=np.ones(len(self.mean));decay[6:]=2**(-days/730);center=np.zeros(len(self.mean))
        for team,start in self.teams.items():
            if self.divisions[team]==2:center[start]=-self.division_gap/2;center[start+1]=self.division_gap/2
        self.mean=center+decay*(self.mean-center);self.cov*=decay[:,None]*decay[None,:]
        diffusion=[.1,.1,.03,.03,.03,.03]
        for _ in self.teams:diffusion.extend([1.,1.,.05 if self.conversion_std>0 else 0.,.05 if self.conversion_std>0 else 0.,
                                             .02 if self.venue_std>0 else 0.,.02 if self.venue_std>0 else 0.])
        self.cov+=np.diag((np.array(diffusion)*self.process)**2*days/7);self.date=date

    def design(self,home,away,market=False,division=1):
        design=super().design(home,away,market)
        if division==2:design[0,4]=1;design[1,5]=1
        return design

    def predict(self,home,away,division=1):
        design=self.design(home,away,True,division);mean=design@self.mean
        return goal_probabilities(*np.exp(mean))[0],mean,design@self.cov@design.T

    def update_day(self,markets,xgs,goals):
        if markets:
            design=np.concatenate([self.design(h,a,True,d) for h,a,_,d,_ in markets])
            values=np.concatenate([value for _,_,value,_,_ in markets])
            variance=np.concatenate([np.full(2,(self.market_noise*factor)**2) for _,_,_,_,factor in markets])
            self.mean,self.cov=gaussian_update(self.mean,self.cov,design,values,variance)
            self.market_pairs+=len(markets)
            for h,a,_,division,_ in markets:
                self.market_count[h]+=1;self.market_count[a]+=1
                counts=self.top_count if division==1 else self.lower_count
                counts[h]+=1;counts[a]+=1
        designs=[];values=[];weights=[]
        for observations,weight,is_goal in [(xgs,self.xg_weight,False),(goals,self.goal_weight,True)]:
            if weight<=0:continue
            for h,a,value,division in observations:
                designs.append(self.design(h,a,is_goal,division));values.extend(value);weights.extend([weight,weight])
        if designs:
            self.mean,self.cov,info=weighted_laplace(self.mean,self.cov,np.concatenate(designs),np.array(values),np.array(weights))
            self.max_gradient=max(self.max_gradient,info['residual']);self.max_iterations=max(self.max_iterations,info['iterations'])
        if self.xg_weight>0:
            self.xg_pairs+=len(xgs)
            for h,a,_,_ in xgs:self.xg_count[h]+=1;self.xg_count[a]+=1
        if self.goal_weight>0:self.goal_pairs+=len(goals)


def division_history(data,config,division_gap=0.,include_lower=True):
    data=data if include_lower else data[data.division==1]
    rows=[];audits=[];transitions=[]
    for league,frame in data.groupby('league',sort=True):
        state=DivisionState(division_gap,**config)
        for date,batch in frame.sort_values(['date','division','home','away']).groupby('date',sort=True):
            participants={(r.home,int(r.division)) for r in batch.itertuples()}|{(r.away,int(r.division)) for r in batch.itertuples()}
            for team,division in sorted(participants):state.register(team,division,date)
            state.advance(date);markets=[];xgs=[];goals=[]
            for r in batch.itertuples():
                if r.focal:
                    p,mean,cov=state.predict(r.home,r.away,int(r.division))
                    row={k:getattr(r,k) for k in KEYS};row.update({f'state_{c}':v for c,v in zip(['A','D','H'],p)})
                    row.update(home_rate=np.exp(mean[0]),away_rate=np.exp(mean[1]),home_top_history=state.top_count[r.home],away_top_history=state.top_count[r.away],
                               home_lower_history=state.lower_count[r.home],away_lower_history=state.lower_count[r.away],
                               lower_home_pace=state.mean[4],lower_away_pace=state.mean[5])
                    rows.append(row)
                price=np.array([r.market_log_home_rate,r.market_log_away_rate])
                if r.inverse_valid and np.isfinite(price).all():markets.append((r.home,r.away,price,int(r.division),r.market_noise_multiplier))
                xg=np.array([r.home_xg,r.away_xg]);goal=np.array([r.home_goals,r.away_goals])
                if np.isfinite(xg).all():xgs.append((r.home,r.away,xg,int(r.division)))
                if np.isfinite(goal).all():goals.append((r.home,r.away,goal,int(r.division)))
            state.update_day(markets,xgs,goals)
        audits.append(dict(league=league,n_teams=len(state.teams),n_market_updates=state.market_pairs,n_goal_updates=state.goal_pairs,
            n_xg_updates=state.xg_pairs,n_transitions=len(state.transitions),max_map_residual=state.max_gradient,
            max_map_iterations=state.max_iterations,covariance_min_eigenvalue=float(np.linalg.eigvalsh(state.cov).min())))
        transitions.extend(dict(league=league,**r) for r in state.transitions)
    return pd.DataFrame(rows),audits,transitions


def transition_flags(data):
    output=[]
    for league,frame in data[data.division==1].groupby('league',sort=True):
        teams={s:set(g.home)|set(g.away) for s,g in frame.groupby('season')}
        old_count=defaultdict(int);season_count=defaultdict(int)
        for date,batch in frame.sort_values(['date','home','away']).groupby('date',sort=True):
            for r in batch.itertuples():
                previous=f'{int(r.season[:4])-1}-{r.season[:4]}'
                promoted=lambda team:team not in teams.get(previous,set()) and season_count[(r.season,team)]<5
                if r.focal:
                    cold=min(old_count[r.home],old_count[r.away])<5
                    transition=promoted(r.home) or promoted(r.away)
                    output.append({**{k:getattr(r,k) for k in KEYS},'cold_start':cold,'promoted_start':transition,'transfer_gate':bool(cold or transition),
                                   'old_history_min':min(old_count[r.home],old_count[r.away])})
            for r in batch.itertuples():
                season_count[(r.season,r.home)]+=1;season_count[(r.season,r.away)]+=1
                if r.focal:old_count[r.home]+=1;old_count[r.away]+=1
    return pd.DataFrame(output)
