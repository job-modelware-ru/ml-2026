"""Monthly ridge player effects conditional on teammates, opponents and clubs."""
import json
from collections import defaultdict,deque
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from dynamic_xg_experiment import build_ratings,COLUMNS
from enriched_features_experiment import all_league_features,load_enriched
from experiment import ROOT,CLASSES
from hierarchical_outcomes import components
from import_lineups import CACHE,KEYS,reference,align_games,load_players,digest
from lineup_change_experiment import typical
from lineup_experiment import PLAYER
from lineup_strong_experiment import split
from market_residual import encode,individual_loss,interval
from monthly_adaptation import training_before
from multihorizon_experiment import forecast

ALPHAS=[.1,1.,10.]
ADJUSTED=[f'{side}_player_{kind}{suffix}' for side in ['home','away']
          for kind in ['attack','vulnerability'] for suffix in ['', '_change']]
GROUPS={'matched_base':COLUMNS,'naive':COLUMNS+PLAYER,'adjusted':COLUMNS+ADJUSTED}


def design_row(own,opponents,club,opponent_club,league):
    row={f'attack:{int(p)}':1/11 for p in own}
    row.update({f'defense:{int(p)}':1/11 for p in opponents})
    row.update({f'club_attack:{int(club)}':1.,f'club_defense:{int(opponent_club)}':1.,f'league:{league}':1.})
    return row


def valid_squads(row,starters):
    h=starters.get((row.game_id,row.home_club_id),[])
    a=starters.get((row.game_id,row.away_club_id),[])
    return h,a,len(h)==len(set(h))==11 and len(a)==len(set(a))==11 and not(set(h)&set(a))


def fit_ratings(history,starters,alpha):
    rows=[];target=[]
    for r in history.itertuples():
        h,a,valid=valid_squads(r,starters)
        if not valid or not np.isfinite([r.home_xg,r.away_xg]).all():continue
        rows.extend([design_row(h,a,r.home_club_id,r.away_club_id,r.league),
                     design_row(a,h,r.away_club_id,r.home_club_id,r.league)])
        target.extend([r.home_xg-r.home_expected_xg,r.away_xg-r.away_expected_xg])
    if not rows:return {},0
    vectorizer=DictVectorizer()
    x=vectorizer.fit_transform(rows)
    model=Ridge(alpha=alpha,solver='lsqr',tol=1e-8,max_iter=5000).fit(x,target)
    return dict(zip(vectorizer.get_feature_names_out(),model.coef_)),len(rows)//2


def squad_strength(squad,weights):
    return np.array([np.mean([weights.get(f'{kind}:{int(p)}',0.) for p in squad])
                     for kind in ['attack','defense']])


def causal_features(data,starters,alpha):
    recent=defaultdict(lambda:deque(maxlen=5));rows=[];boundaries=[]
    for month,batch in data.groupby(data.date.dt.to_period('M'),sort=True):
        cutoff=month.start_time
        history=data[data.date<cutoff]
        weights,n=fit_ratings(history,starters,alpha)
        boundaries.append(dict(month=str(month),rating_cutoff=str(cutoff.date()),
            rating_train_end=str(history.date.max().date()) if len(history) else '',n_rating_matches=n,alpha=alpha))
        for date,day in batch.groupby('date',sort=True):
            updates=[]
            for r in day.itertuples():
                h,a,valid=valid_squads(r,starters)
                row={k:getattr(r,k) for k in KEYS};row['lineup_complete']=valid
                for side,club,squad in [('home',r.home_club_id,h),('away',r.away_club_id,a)]:
                    usual=typical(recent[club]);current=squad_strength(squad,weights) if valid else np.zeros(2)
                    change=current-squad_strength(usual,weights) if valid and usual is not None else np.zeros(2)
                    for i,kind in enumerate(['attack','vulnerability']):
                        row[f'{side}_player_{kind}']=current[i]
                        row[f'{side}_player_{kind}_change']=change[i]
                rows.append(row)
                updates.extend([(r.home_club_id,h if valid else None),(r.away_club_id,a if valid else None)])
            for club,squad in updates:recent[club].append(squad)
    return pd.DataFrame(rows),pd.DataFrame(boundaries)


def load():
    manifest=json.loads((ROOT/'data/lineup_manifest.json').read_text())
    for name,meta in manifest['sources'].items():
        if digest(CACHE/name)!=meta['sha256']:raise ValueError(f'Source changed: {name}')
    fixtures,_=align_games(pd.read_csv(CACHE/'games.csv.gz'),reference(CACHE))
    starters,_=load_players(CACHE,fixtures)
    fixtures.date=pd.to_datetime(fixtures.date)
    team=all_league_features(load_enriched())
    joined=team.merge(fixtures[KEYS+['game_id','home_club_id','away_club_id']],on=KEYS,validate='one_to_one')
    if len(joined)!=6396:raise ValueError('Incomplete xG fixture mapping')
    naive=pd.read_csv(ROOT/'data/lineup_features.csv',parse_dates=['date'])
    joined=joined.merge(naive[KEYS+PLAYER],on=KEYS,validate='one_to_one')
    return joined.sort_values(['date','league','home','away']).reset_index(drop=True),starters


def summarize(pred):
    rows=[]
    for scope,g in [('all',pred),*[(f'league:{v}',g) for v,g in pred.groupby('league')],
                    *[(f'season:{v}',g) for v,g in pred.groupby('season')]]:
        y=encode(g);weeks=g.date.dt.to_period('W-SUN').astype(str).to_numpy()
        base=g[[f'matched_base_{c}' for c in CLASSES]].to_numpy()
        naive=g[[f'naive_{c}' for c in CLASSES]].to_numpy()
        bd,bw=components(base,y)
        for name in GROUPS:
            p=g[[f'{name}_{c}' for c in CLASSES]].to_numpy();loss=individual_loss(p,y);d,w=components(p,y)
            delta=loss-individual_loss(base,y);lo,hi=interval(delta,weeks)
            dn=loss-individual_loss(naive,y);nl,nh=interval(dn,weeks)
            rows.append(dict(scope=scope,model=name,n=len(g),log_loss=loss.mean(),accuracy=(p.argmax(1)==y).mean(),
                brier=((p-np.eye(3)[y])**2).sum(1).mean(),delta_base=delta.mean(),ci_low=lo,ci_high=hi,
                delta_naive=dn.mean(),naive_low=nl,naive_high=nh,
                delta_draw=(d-bd).mean(),delta_winner=(w-bw).mean()))
    return pd.DataFrame(rows)


def main():
    out=ROOT/'results/adjusted_players';out.mkdir(parents=True,exist_ok=True)
    team,starters=load()
    settings=pd.read_csv(ROOT/'results/dynamic_xg/selection.csv').query('selected')
    cache={};boundaries=[]
    for eta in settings.eta.unique():
        long=team.merge(build_ratings(team,eta),on=KEYS,validate='one_to_one')
        for alpha in ALPHAS:
            feat,bounds=causal_features(long,starters,alpha)
            cache[eta,alpha]=long.merge(feat,on=KEYS,validate='one_to_one')
            boundaries.append(bounds.assign(eta=eta))
            print('ratings',eta,alpha,flush=True)
    tuning=[];forecasts=[];fits=[];aggregates=[];coverage=[]
    for s in settings.itertuples():
        choices=[]
        for alpha in ALPHAS:
            data=cache[s.eta,alpha];complete=data[data.lineup_complete].copy()
            fit,val,_=split(complete,s.season)
            loss=individual_loss(forecast(fit,val,GROUPS['adjusted'],s),encode(val)).mean()
            choices.append((loss,-alpha))
        _,negative=min(choices);selected=-negative
        tuning.extend(dict(season=s.season,rating_alpha=-a,validation_log_loss=l,selected=-a==selected) for l,a in choices)
        data=cache[s.eta,selected];complete=data[data.lineup_complete].copy()
        coverage.append(dict(season=s.season,n_test_all=int((data.season==s.season).sum()),
            n_test_complete=int((complete.season==s.season).sum()),rating_alpha=selected))
        test=complete[complete.season==s.season].copy();test['month']=test.date.dt.to_period('M')
        aggregates.append(test[KEYS+ADJUSTED].assign(rating_alpha=selected))
        for month,batch in test.groupby('month',sort=True):
            cutoff=month.start_time;train=training_before(complete,cutoff)
            assert train.date.max()<cutoff<=batch.date.min()
            part=batch[KEYS+['target']].copy()
            for name,columns in GROUPS.items():
                p=forecast(train,batch,columns,s)
                part[[f'{name}_{c}' for c in CLASSES]]=p
            forecasts.append(part)
            fits.append(dict(season=s.season,month=str(month),cutoff=str(cutoff.date()),n_train=len(train),
                train_end=str(train.date.max().date()),n_test=len(batch),rating_alpha=selected))
        print('evaluation',s.season,'rating alpha',selected,flush=True)
    pred=pd.concat(forecasts,ignore_index=True)
    assert len(pred)==3198
    metrics=summarize(pred)
    frames={'predictions':pred,'metrics':metrics,'tuning':pd.DataFrame(tuning),'fits':pd.DataFrame(fits),
        'rating_fits':pd.concat(boundaries,ignore_index=True),'features':pd.concat(aggregates,ignore_index=True),
        'coverage':pd.DataFrame(coverage)}
    for name,frame in frames.items():frame.to_csv(out/f'{name}.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=metrics[(metrics.model=='adjusted')];x=m.delta_base.to_numpy()
    fig,ax=plt.subplots(figsize=(9,5))
    ax.errorbar(x,range(len(m)),xerr=[x-m.ci_low.to_numpy(),m.ci_high.to_numpy()-x],fmt='o',capsize=4)
    ax.set_yticks(range(len(m)),m.scope);ax.axvline(0,color='black',lw=1)
    ax.set_xlabel('Adjusted player ratings minus matched monthly base: log loss, 95% CI')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    paths=['src/adjusted_players.py','docs/adjusted_players_protocol.md','data/enriched_matches.csv',
        'data/lineup_features.csv','data/lineup_manifest.json','results/dynamic_xg/selection.csv']
    (out/'run.json').write_text(json.dumps(dict(protocol='2.9',protocol_commit='99996db',run_date='2026-11-22',
        primary='adjusted_minus_matched_base',n_matches=len(pred),market_compared=False,
        timestamp_matched_market_comparison=False,feature_groups=GROUPS,
        source_sha256={name:digest(CACHE/name) for name in json.loads((ROOT/'data/lineup_manifest.json').read_text())['sources']},
        sha256={p:digest(ROOT/p) for p in paths}),indent=2)+'\n')
    print(metrics.to_string(index=False))


if __name__=='__main__':main()
