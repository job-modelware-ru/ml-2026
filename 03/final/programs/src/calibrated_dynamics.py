"""Past-only covariance scale estimation from a frozen market-state observer."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from division_market_state import DivisionState
from jump_goal_state import JumpGoalState
from import_lineups import KEYS


def price_statistics(state,markets):
    h=np.concatenate([state.design(a,b,True,d) for a,b,_,d,_ in markets]);y=np.concatenate([v for _,_,v,_,_ in markets])
    r=np.concatenate([np.full(2,(state.market_noise*factor)**2) for _,_,_,_,factor in markets]);innovation=y-h@state.mean
    s=h@state.cov@h.T+np.diag(r);factor=cho_factor(s,lower=True);quad=float(innovation@cho_solve(factor,innovation))
    return dict(date=str(state.date.date()),n_observations=len(y),normalized_innovation=quad/len(y),
        log_likelihood=-.5*(len(y)*np.log(2*np.pi)+2*np.log(np.diag(factor[0])).sum()+quad))


class PriceObserver(DivisionState):
    def __init__(self,division_gap,**config):super().__init__(division_gap,**config);self.records=[]
    def update_day(self,markets,xgs,goals):
        if markets:self.records.append(price_statistics(self,markets))
        super().update_day(markets,xgs,goals)


class CalibratedState(JumpGoalState):
    def __init__(self,division_gap,schedule,jump_std,hazard,family,**config):
        super().__init__(division_gap,jump_std,hazard,'identity' if family=='gaussian' else family,**config)
        self.schedule=schedule;self.scale=1.;self.base_process=config['process'];self.base_market_noise=config['market_noise'];self.records=[]
    def register(self,team,division=1,date=None):
        n=len(self.mean);super().register(team,division,date)
        if len(self.mean)>n:self.cov[n:,n:]*=self.scale**2
    def advance(self,date):
        scale=float(self.schedule.get(str(date.to_period('M')),1.))
        if not .05<=scale<=2.:raise ValueError('Calibration outside fixed bounds')
        self.cov*= (scale/self.scale)**2;self.scale=scale
        self.process=self.base_process*scale;self.market_noise=self.base_market_noise*scale
        super().advance(date)
    def update_day(self,markets,xgs,goals):
        row=price_statistics(self,markets) if markets else None
        super().update_day(markets,xgs,goals)
        if row is not None:
            row['scale']=self.scale
            row['posterior_jump_probability']=self.trace[-1]['posterior_jump_probability'] if self.family=='mixture' and self.trace else np.nan
            self.records.append(row)


def scale_curve(records,calendar):
    records=records.copy();records['date']=pd.to_datetime(records.date);rows=[]
    for league,frame in calendar.groupby('league'):
        observed=records[records.league==league]
        for month in sorted(frame.date.dt.to_period('M').unique()):
            cutoff=month.start_time;past=observed[(observed.date<cutoff)&(observed.date>=cutoff-pd.Timedelta(days=365))]
            n=int(past.n_observations.sum());nis=float(np.average(past.normalized_innovation,weights=past.n_observations)) if n else np.nan
            fallback=n<100;raw=float(np.sqrt(max(nis,0))) if n else np.nan;scale=1. if fallback else float(np.clip(raw,.05,2.))
            rows.append(dict(league=league,month=str(month),cutoff=str(cutoff.date()),train_end=str(past.date.max().date()) if len(past) else None,
                n_days=len(past),n_observations=n,dimension_weighted_nis=nis,raw_scale=raw,scale=scale,fallback=fallback))
    return pd.DataFrame(rows)


def history(data,config,variant,mode,schedule=None,jump_std=0.,hazard=0.,family='gaussian'):
    data=data if variant['include_lower'] else data[data.division==1];rows=[];audits=[];traces=[]
    for league,frame in data.groupby('league',sort=True):
        if mode=='observer':state=PriceObserver(variant['division_gap'],**config)
        else:
            curve=schedule[schedule.league==league];mapping=dict(zip(curve.month,curve.scale))
            state=CalibratedState(variant['division_gap'],mapping,jump_std,hazard,family,**config)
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
        records=pd.DataFrame(state.records)
        audits.append(dict(league=league,n_teams=len(state.teams),n_market_updates=state.market_pairs,n_xg_updates=state.xg_pairs,n_goal_updates=state.goal_pairs,
            max_map_residual=state.max_gradient,max_map_iterations=state.max_iterations,covariance_min_eigenvalue=float(np.linalg.eigvalsh(state.cov).min()),
            dimension_weighted_nis=float(np.average(records.normalized_innovation,weights=records.n_observations)) if len(records) else np.nan))
        traces.extend(dict(league=league,**r) for r in state.records)
    return pd.DataFrame(rows),audits,pd.DataFrame(traces)
