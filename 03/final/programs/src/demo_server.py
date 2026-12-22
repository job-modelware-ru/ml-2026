"""Local historical prediction demo: inference runs on the Python server."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from functools import lru_cache
import argparse
import json
from multileague_service import league_context,predict_match,research_results
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from experiment import ROOT,CLASSES,load_matches,make_features
from advanced_experiment import probabilities,goal_probabilities
from draw_experiment import fit_team_model,rates

@lru_cache(maxsize=1)
def dataset():
    return load_matches(ROOT/'data/matches.csv')[0]

@lru_cache(maxsize=3)
def models(season):
    df=dataset()
    train=make_features(df[df.season<season].reset_index(drop=True))
    tuning=pd.read_csv(ROOT/'results/advanced/tuning.csv')
    candidates=tuning[(tuning.test_season==season)&(tuning.model=='elo')].sort_values(['validation_log_loss','value'])
    if candidates.empty:raise ValueError('Unsupported historical season')
    c=float(candidates.iloc[0].value)
    elo=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000))
    elo.fit(train[['elo_diff']],train.target)
    selection=pd.read_csv(ROOT/'results/draws/selections.csv').set_index('season').loc[season]
    half_life=None if pd.isna(selection.half_life_days) else float(selection.half_life_days)
    team=fit_team_model(train,float(selection.alpha),half_life)
    return elo,team,str(train.date.max().date())

def context():
    df=dataset()
    seasons=sorted(df.season.unique())[3:]
    return {s:{'teams':sorted(set(df[df.season==s].home)|set(df[df.season==s].away)),'min_date':str(df[df.season==s].date.min().date()),'max_date':str(df[df.season==s].date.max().date())} for s in seasons}

@lru_cache(maxsize=128)
def updated_team_model(season,cutoff):
    selection=pd.read_csv(ROOT/'results/rolling/selections.csv').set_index('season').loc[season]
    half_life=None if pd.isna(selection.half_life_days) else float(selection.half_life_days)
    history=dataset()[dataset().date<pd.Timestamp(cutoff)]
    return fit_team_model(history,float(selection.alpha),half_life),str(history.date.max().date())

def updated_prediction(season,when,fixture):
    selection=pd.read_csv(ROOT/'results/rolling/selections.csv').set_index('season').loc[season]
    interval=None if pd.isna(selection.interval_days) else int(selection.interval_days)
    ledger=pd.read_csv(ROOT/'results/rolling/updates.csv')
    match=(ledger.season==season)&(ledger.phase=='evaluation')&(pd.to_datetime(ledger.forecast_date)<=when)
    match &= ledger.interval_days.isna() if interval is None else ledger.interval_days==interval
    eligible=ledger[match].sort_values('forecast_date')
    cutoff=pd.Timestamp(eligible.iloc[-1].forecast_date) if not eligible.empty else when
    if interval is not None and (when-cutoff).days>=interval:cutoff=when
    model,through=updated_team_model(season,str(cutoff.date()))
    h,a=rates(model,fixture)
    return goal_probabilities(h,a)[0],through,interval

def predict(season,date,home,away):
    available=context()
    if season not in available:raise ValueError('Выберите доступный исторический сезон.')
    if home==away:raise ValueError('Выберите разные команды.')
    info=available[season]
    if home not in info['teams'] or away not in info['teams']:raise ValueError('Команда отсутствует в выбранном сезоне.')
    when=pd.Timestamp(date)
    if not pd.Timestamp(info['min_date'])<=when<=pd.Timestamp(info['max_date']):raise ValueError('Дата должна находиться в пределах выбранного сезона.')
    history=dataset()[dataset().date<when].copy()
    fixture=pd.DataFrame([{'season':season,'date':when,'home':home,'away':away,'home_goals':0.,'away_goals':0.,'target':'D'}])
    combined=pd.concat([history,fixture],ignore_index=True)
    features=make_features(combined).iloc[[-1]]
    elo,team,trained_through=models(season)
    if pd.Timestamp(trained_through)>=when:raise ValueError('Model training overlaps prediction date')
    ep=probabilities(elo,features[['elo_diff']])[0]
    h,a=rates(team,fixture)
    tp=goal_probabilities(h,a)[0]
    updated,updated_through,interval=updated_prediction(season,when,fixture)
    assert pd.Timestamp(updated_through)<when
    return {'season':season,'date':str(when.date()),'home':home,'away':away,'trained_through':trained_through,'history_through':str(history.date.max().date()),'updated_trained_through':updated_through,'update_interval_days':interval,'elo_difference':float(features.elo_diff.iloc[0]),'elo':dict(zip(CLASSES,map(float,ep))),'team_poisson':dict(zip(CLASSES,map(float,tp))),'team_poisson_updated':dict(zip(CLASSES,map(float,updated))),'expected_goals':{'home':float(h[0]),'away':float(a[0])},'historical_demo':True}

HTML='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Футбольная ML-лаборатория</title>
<style>body{font:16px system-ui;background:#f3f5f8;color:#152333;max-width:940px;margin:40px auto;padding:0 20px}h1{font-size:30px}section{background:white;border-radius:14px;padding:24px;margin:18px 0;border:1px solid #dfe5ed}.controls{display:grid;grid-template-columns:1fr 1fr;gap:18px}label{display:grid;gap:7px}select,input,button{font:inherit;padding:11px;border:1px solid #bbc7d5;border-radius:8px}button{background:#174f85;color:white;margin-top:20px;cursor:pointer}button:disabled{opacity:.5}.muted{color:#53647a;font-size:14px}.bar{height:12px;background:#e4ebf3;border-radius:5px;margin:8px 0 18px}.fill{height:100%;background:#2479b3;border-radius:5px}.models{display:grid;grid-template-columns:1fr 1fr;gap:24px}#error{color:#a32727}#results[hidden]{display:none}@media(max-width:600px){.controls,.models{grid-template-columns:1fr}}</style>
<h1>Футбольная ML-лаборатория</h1><p>Вероятности исхода до матча и сравнение двух моделей.</p>
<section><strong>Исторический эксперимент</strong><p class="muted">Доступны сезоны 2022/23–2024/25. Elo-классификатор и исходная голевая модель обучены до начала сезона. Рейтинг Elo обновляется по завершённым дням, третья модель переобучается на прошлых матчах по выбранному интервалу. Можно сравнить и гипотетическую пару команд; актуальные составы и травмы не учитываются.</p>
<form id="form"><div class="controls"><label>Сезон<select id="season"></select></label><label>Дата прогноза<input type="date" id="date" required></label><label>Хозяева<select id="home"></select></label><label>Гости<select id="away"></select></label></div><button id="submit">Рассчитать вероятности</button><p id="error" role="alert"></p></form></section>
<section id="results" hidden><h2 id="match"></h2><p id="dates" class="muted"></p><div class="models"><div id="elo"></div><div id="poisson"></div><div id="updated"></div></div><p id="updated-date" class="muted"></p><p id="goals"></p><p class="muted">В проведённом сравнении Elo показал более низкий log loss. Нулевая доля выбранных ничьих не означает нулевую вероятность ничьи. Показанные значения — результаты моделей, а не достоверно известные частоты будущих событий.</p></section>
<script>
const $=id=>document.getElementById(id);let ctx={};
function choices(select,values){select.replaceChildren(...values.map(v=>{let o=document.createElement('option');o.value=v;o.textContent=v;return o}))}
function refresh(){let c=ctx[$('season').value];choices($('home'),c.teams);choices($('away'),c.teams);$('away').selectedIndex=1;$('date').min=c.min_date;$('date').max=c.max_date;$('date').value=c.max_date;$('results').hidden=true}
function showModel(id,title,p){let el=$(id);el.replaceChildren();let h=document.createElement('h3');h.textContent=title;el.append(h);for(let [c,label] of [['H','Победа хозяев'],['D','Ничья'],['A','Победа гостей']]){let text=document.createElement('div');text.textContent=label+': '+(100*p[c]).toFixed(1)+'%';let bar=document.createElement('div');bar.className='bar';let fill=document.createElement('div');fill.className='fill';fill.style.width=100*p[c]+'%';bar.append(fill);el.append(text,bar)}}
$('season').onchange=refresh;
$('form').onsubmit=async e=>{e.preventDefault();$('error').textContent='';$('submit').disabled=true;$('results').hidden=true;try{let q=new URLSearchParams({season:$('season').value,date:$('date').value,home:$('home').value,away:$('away').value});let r=await fetch('/api/predict?'+q);let d=await r.json();if(!r.ok)throw Error(d.error);$('match').textContent=d.home+' — '+d.away;$('dates').textContent='Дата: '+d.date+' · Исходное обучение до '+d.trained_through+' · История Elo до '+d.history_through;showModel('elo','Elo + логистическая регрессия',d.elo);showModel('poisson','Сила атаки и защиты + Пуассон',d.team_poisson);showModel('updated','Командная модель с обновлением',d.team_poisson_updated);$('updated-date').textContent='Обновляемая модель: обучение до '+d.updated_trained_through+' · Интервал '+d.update_interval_days+' дней';$('goals').textContent='Ожидаемые голы исходной модели Пуассона: '+d.expected_goals.home.toFixed(2)+' : '+d.expected_goals.away.toFixed(2);$('results').hidden=false}catch(err){$('error').textContent=err.message}finally{$('submit').disabled=false}};
fetch('/api/context').then(r=>{if(!r.ok)throw Error('Не удалось загрузить данные');return r.json()}).then(d=>{ctx=d;choices($('season'),Object.keys(d));$('season').selectedIndex=Object.keys(d).length-1;refresh()}).catch(e=>{$('error').textContent=e.message;$('submit').disabled=true});
</script></html>'''

class Handler(BaseHTTPRequestHandler):
    def respond(self,status,body,content_type='application/json; charset=utf-8'):
        encoded=body.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(encoded)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        request=urlparse(self.path)
        if request.path=='/':return self.respond(200,(ROOT/'web/index.html').read_text(encoding='utf-8'),'text/html; charset=utf-8')
        if request.path=='/legacy':return self.respond(200,HTML,'text/html; charset=utf-8')
        try:
            if request.path=='/api/leagues':result=league_context()
            elif request.path=='/api/forecast':
                q=parse_qs(request.query)
                if not all(k in q for k in ['league','season','date','home','away']):raise ValueError('Укажите лигу, сезон, дату и команды.')
                flag=q.get('draw_rule',['0'])[0]
                if flag not in ['0','1']:raise ValueError('Некорректное правило выбора ничьей.')
                result=predict_match(*(q[k][0] for k in ['league','season','date','home','away']),group=q.get('group',['elo'])[0],draw_rule=flag=='1')
            elif request.path=='/api/research':
                q=parse_qs(request.query)
                result=research_results(q.get('league',['bundesliga'])[0],q.get('season',['all'])[0])
            elif request.path=='/api/context':result=context()
            elif request.path=='/api/predict':
                q=parse_qs(request.query)
                if not all(k in q for k in ['season','date','home','away']):raise ValueError('Укажите сезон, дату и две команды.')
                result=predict(*(q[k][0] for k in ['season','date','home','away']))
            else:return self.respond(404,json.dumps({'error':'Not found'}))
            self.respond(200,json.dumps(result,ensure_ascii=False))
        except ValueError as error:self.respond(400,json.dumps({'error':str(error)},ensure_ascii=False))
        except Exception:
            self.respond(500,json.dumps({'error':'Не удалось выполнить прогноз. Проверьте наличие результатов экспериментов.'},ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    print(f'Historical demo: http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()

if __name__=='__main__':main()
