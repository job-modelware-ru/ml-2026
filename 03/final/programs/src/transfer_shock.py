"""Past-only capital transfer shocks and a pooled market-rate correction."""
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from import_lineups import KEYS

KINDS=['incoming_log_value','outgoing_log_value','incoming_log_count','outgoing_log_count','incoming_log_missing','outgoing_log_missing','net_fraction','turnover_fraction']
CONTROL=['own_rate','opponent_rate','own_history','opponent_history','own_days_first','opponent_days_first','own_days_last','opponent_days_last','own_capital_known','opponent_capital_known',
         'home','country_epl','country_laliga','country_bundesliga','home_epl','home_laliga','home_bundesliga']
TRANSFER=[f'{who}_{k}' for who in ['own','opponent'] for k in KINDS]


def calendar_history(fixtures):
    count=defaultdict(int);season_count=defaultdict(int);first={};last={};rows=[]
    for day,batch in fixtures.sort_values(['date','league','home','away']).groupby('date',sort=True):
        updates=[]
        for r in batch.itertuples():
            row={k:getattr(r,k) for k in KEYS}
            for side,club in [('home',r.home),('away',r.away)]:
                key=(r.league,club);row[f'{side}_history']=np.log1p(count[key]);row[f'{side}_days_first']=min(1095,(day-first[key]).days) if key in first else 1095
                row[f'{side}_days_last']=min(365,(day-last[key]).days) if key in last else 365
                row[f'{side}_season_count']=season_count[(r.league,r.season,club)];updates.append((key,r.season))
            rows.append(row)
        for key,season in updates:count[key]+=1;season_count[(key[0],season,key[1])]+=1;first.setdefault(key,day);last[key]=day
    return fixtures[KEYS].merge(pd.DataFrame(rows),on=KEYS,validate='one_to_one')


def build_features(fixtures,events,capital,lag,half_life):
    frame=calendar_history(fixtures).merge(capital[KEYS+['value_log_total_diff','value_log_total_mean','home_value_roster_known','away_value_roster_known']],on=KEYS,validate='one_to_one')
    event_groups={(league,club):g for (league,club),g in events[events.lag==lag].groupby(['league','club'])};rows=[]
    for r in frame.itertuples():
        row={k:getattr(r,k) for k in KEYS};row['transfer_exposed']=False
        for side,club,sign in [('home',r.home,1),('away',r.away,-1)]:
            for k in ['history','days_first','days_last','season_count']:row[f'{side}_{k}']=getattr(r,f'{side}_{k}')
            total=np.expm1(r.value_log_total_mean+sign*r.value_log_total_diff/2)
            known=bool(getattr(r,f'{side}_value_roster_known') and total>0);row[f'{side}_capital_known']=float(known)
            group=event_groups.get((r.league,club));amount={};counts={};missing={}
            if group is not None:group=group[(group.available_at<r.date)&(group.available_at>=r.date-pd.Timedelta(days=180))]
            for direction in ['incoming','outgoing']:
                g=group[group.direction==direction] if group is not None else None
                if g is None or not len(g):amount[direction]=counts[direction]=missing[direction]=0.
                else:
                    weight=2.**(-((r.date-g.available_at).dt.total_seconds().to_numpy()/86400)/half_life)
                    amount[direction]=float(np.dot(weight,g.value_eur.to_numpy()/1e6));counts[direction]=float(weight.sum());missing[direction]=float(weight[~g.value_known.to_numpy()].sum());row['transfer_exposed']=True
                row[f'{side}_{direction}_log_value']=np.log1p(amount[direction]);row[f'{side}_{direction}_log_count']=np.log1p(counts[direction]);row[f'{side}_{direction}_log_missing']=np.log1p(missing[direction])
            row[f'{side}_net_fraction']=float(np.clip((amount['incoming']-amount['outgoing'])/max(1.,total),-2,2)) if known else 0.
            row[f'{side}_turnover_fraction']=float(min(4,(amount['incoming']+amount['outgoing'])/max(1.,total))) if known else 0.
        rows.append(row)
    return pd.DataFrame(rows)


def design(frame,rates,include_transfers=True):
    rows=[]
    for i,r in enumerate(frame.itertuples()):
        for side,other,is_home,j in [('home','away',1.,0),('away','home',0.,1)]:
            row=dict(own_rate=rates[i,j],opponent_rate=rates[i,1-j],home=is_home)
            for kind in ['history','days_first','days_last','capital_known']:
                row[f'own_{kind}']=getattr(r,f'{side}_{kind}');row[f'opponent_{kind}']=getattr(r,f'{other}_{kind}')
            for league in ['epl','laliga','bundesliga']:row[f'country_{league}']=float(r.league==league);row[f'home_{league}']=is_home*float(r.league==league)
            if include_transfers:
                for kind in KINDS:row[f'own_{kind}']=getattr(r,f'{side}_{kind}');row[f'opponent_{kind}']=getattr(r,f'{other}_{kind}')
            rows.append(row)
    return pd.DataFrame(rows)[CONTROL+(TRANSFER if include_transfers else [])]


def fit_head(x,target,dates,cutoff,alpha):
    cutoff=pd.Timestamp(cutoff);dates=pd.DatetimeIndex(dates)
    if not (dates<cutoff).all() or len(x)!=len(target) or len(x)!=len(dates):raise ValueError('Head shape/cutoff mismatch')
    scaler=StandardScaler().fit(x);z=scaler.transform(x);weight=2.**(-((cutoff-dates).days.to_numpy())/365)
    model=Ridge(alpha=alpha,solver='cholesky').fit(z,target,sample_weight=weight)
    residual=z.T@(weight*(model.predict(z)-target))+alpha*model.coef_
    gradient=float(np.max(np.abs(residual))/(1+np.max(np.abs(z.T@(weight*target)))))
    if gradient>1e-7:raise RuntimeError(f'Dense ridge gradient {gradient}')
    return (scaler,model),dict(n_rows=len(x),n_features=x.shape[1],train_end=str(dates.max().date()),cutoff=str(cutoff.date()),normal_equation_residual=gradient)


def predict_head(model,x):return model[1].predict(model[0].transform(x)).reshape(-1,2)
