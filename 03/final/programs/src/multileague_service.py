"""Compute multi-league predictions with the exact frozen research configurations."""
from functools import lru_cache
import pandas as pd
import numpy as np
from experiment import ROOT,CLASSES,load_matches,make_features
from transfer_experiment import new_classifier,CONFIG
from advanced_experiment import probabilities
from draw_experiment import decisions

LEAGUES={'epl':'АПЛ','bundesliga':'Бундеслига','laliga':'Ла Лига'}

@lru_cache(maxsize=3)
def league_data(league):
    if league not in LEAGUES:raise ValueError('Выберите доступную лигу.')
    if league=='epl':
        df,_=load_matches(ROOT/'data/matches.csv')
        df['season']=df.season.str.replace('epl_','',regex=False)
        return df
    df=pd.read_csv(ROOT/'data/league_matches.csv',parse_dates=['date'])
    df=df[df.league==league].sort_values(['date','home','away']).reset_index(drop=True)
    df['target']=np.where(df.home_goals>df.away_goals,'H',np.where(df.home_goals==df.away_goals,'D','A'))
    return df

def league_context():
    result={}
    for league,title in LEAGUES.items():
        df=league_data(league)
        seasons={}
        for season in CONFIG['test_seasons']:
            part=df[df.season==season]
            seasons[season]={'teams':sorted(set(part.home)|set(part.away)),'min_date':str(part.date.min().date()),'max_date':str(part.date.max().date())}
        result[league]={'title':title,'seasons':seasons}
    return result

@lru_cache(maxsize=3)
def league_features(league):
    return make_features(league_data(league).copy())

@lru_cache(maxsize=54)
def classifier(league,season,training,group):
    from model_registry import load
    saved=load(league,season,training,group)
    if saved is not None:return saved
    columns=CONFIG['groups'][group]
    selection=pd.read_csv(ROOT/'results/transfer/selections.csv')
    selected=selection[(selection.test_season==season)&(selection['group']==group)].iloc[0]
    # Each history independently initializes and updates Elo: no league mixing.
    source_features=league_features('epl')
    source_features=source_features[source_features.season<season]
    local_features=league_features(league)
    local_features=local_features[local_features.season<season]
    if training=='transfer':train=source_features
    elif training=='local':train=local_features
    else:train=source_features if league=='epl' else pd.concat([source_features,local_features],ignore_index=True)
    model=new_classifier(float(selected.C))
    model.fit(train[columns],train.target)
    return model,columns,float(selected.draw_weight),str(train.date.max().date()),len(train)

def predict_match(league,season,date,home,away,group='elo',draw_rule=False):
    context=league_context()
    if league not in context:raise ValueError('Выберите доступную лигу.')
    if season not in context[league]['seasons']:raise ValueError('Выберите доступный исторический сезон.')
    if group not in CONFIG['groups']:raise ValueError('Выберите Elo или Elo + форма.')
    if draw_rule and group!='form':raise ValueError('Правило ничьей доступно для Elo + форма.')
    info=context[league]['seasons'][season]
    if home==away:raise ValueError('Выберите разные команды.')
    if home not in info['teams'] or away not in info['teams']:raise ValueError('Команда отсутствует в выбранной лиге и сезоне.')
    when=pd.Timestamp(date)
    if not pd.Timestamp(info['min_date'])<=when<=pd.Timestamp(info['max_date']):raise ValueError('Дата должна находиться в пределах выбранного сезона.')
    df=league_data(league)
    past=df[df.date<when].copy()
    fixture=pd.DataFrame([{'season':season,'date':when,'home':home,'away':away,'home_goals':0,'away_goals':0,'target':'D'}])
    features=make_features(pd.concat([past,fixture],ignore_index=True)).iloc[[-1]]
    results=[]
    for training in ['transfer','local','pooled']:
        model,columns,weight,through,n_train=classifier(league,season,training,group)
        if pd.Timestamp(through)>=when:raise ValueError('Обучение модели пересекается с датой прогноза.')
        p=probabilities(model,features[columns])
        # The validated decision-weight experiment applies only to the transfer model.
        applied=weight if draw_rule and training=='transfer' else 1.
        results.append({'training':training,'probabilities':dict(zip(CLASSES,map(float,p[0]))),'most_probable':str(decisions(p)[0]),'decision':str(decisions(p,applied)[0]),'draw_weight':applied,'trained_through':through,'n_train':n_train})
    return {'league':league,'season':season,'date':str(when.date()),'home':home,'away':away,'group':group,'historical_demo':True,'history_through':str(past.date.max().date()),'features':{c:float(features[c].iloc[0]) for c in CONFIG['groups'][group]},'models':results}

def research_results(league,season='all'):
    if league not in ['bundesliga','laliga']:raise ValueError('Серия переноса выполнена для Бундеслиги и Ла Лиги.')
    if season!='all' and season not in CONFIG['test_seasons']:raise ValueError('Недоступный сезон.')
    frame=pd.read_csv(ROOT/f'results/transfer/{"summary" if season=="all" else "metrics"}.csv')
    frame=frame[frame.league==league]
    if season!='all':frame=frame[frame.season==season]
    columns=['model','accuracy','log_loss','brier','macro_f1','recall_D','precision_D']
    return {'league':league,'season':season,'aggregation':'Среднее по сезонам' if season=='all' else 'Один сезон','metrics':frame[columns].to_dict(orient='records'),'limitations':'Исторические данные; параметры выбраны на АПЛ. После оценки эти лиги больше не являются нетронутой выборкой.'}
