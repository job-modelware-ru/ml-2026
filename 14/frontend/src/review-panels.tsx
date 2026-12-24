import { useState } from 'react'
import { Alert, Button } from '@mui/material'
import { useQuery } from '@tanstack/react-query'
import { CheckCircle2 } from 'lucide-react'
import { record } from './api'
import type { Candidate, Validation } from './api'
import { display, explanations, fields, labelField, localDate, ruleNames, statuses } from './domain'
import { Empty, Loading, Pagination, Problem, Status, useApi, useBlob } from './ui'

export function CandidateDetails({candidate,pageIndex}: {candidate:Candidate,pageIndex?:number}) {
  const crop=useBlob('crop',candidate.crop_sha256?candidate.id:undefined)
  const [broken,setBroken]=useState('')
  const d=record(candidate.prediction.detection)
  const n=record(candidate.prediction.normalization)
  const r=record(candidate.prediction.recognition)
  const warnings=[...new Set([d.warnings,n.warnings,r.warnings].flatMap(x=>Array.isArray(x)?x.map(display):[]))]
  return <div className="candidate-detail">
    <div className="crop-shell">
      {!candidate.crop_sha256?<span>Кроп недоступен</span>:crop.isError?<Problem error={crop.error} retry={()=>void crop.refetch()}/>:
        crop.url&&broken===crop.url?<span role="alert">Кроп повреждён.</span>:crop.url?<img src={crop.url} alt="Кроп выбранного поля" onError={()=>setBroken(crop.url??'')}/>:<Loading/>}
    </div>
    <dl className="key-values compact">
      <dt>Исходный текст HTR</dt><dd className="raw-text">{display(r.raw_text)}</dd>
      <dt>Нормализованное</dt><dd>{display(n.normalized_value)}</dd>
      <dt>Предложение</dt><dd>{display(n.suggested_value)}</dd>
      <dt>Детекция YOLO</dt><dd>{typeof d.confidence==='number'?(d.confidence*100).toFixed(1)+'%':'—'} · {display(d.confidence_group)}</dd>
      <dt>Уверенность HTR</dt><dd>{r.recognition_confidence==null?'Оценка недоступна':display(r.recognition_confidence)}</dd>
      <dt>Распознавание</dt><dd>{statuses[String(r.recognition_status)]??display(r.recognition_status)}</dd>
      <dt>Заполненность</dt><dd>{statuses[String(r.occupancy_status)]??display(r.occupancy_status)}</dd>
      <dt>Нормализация</dt><dd>{statuses[String(n.normalization_status)]??display(n.normalization_status)}</dd>
    </dl>
    {warnings.length>0&&<Alert severity="warning">{warnings.map(w=>explanations[w]??w).join(' · ')}</Alert>}
    <details className="technical"><summary>Координаты и версии</summary><p>Страница {pageIndex??'—'} · bbox {display(d.bbox_xyxy)}</p>
      <p>Детектор {display(d.model_version)} · HTR {display(r.model_version)} · нормализация {display(n.normalization_version)}</p></details>
  </div>
}
export function Readiness({v}: {v:Validation}) {
  const readiness=v.confirmation_readiness
  const byType=[
    ['Отсутствуют',readiness.missing_required_fields],['Неверный формат',readiness.invalid_fields],
    ['Без подтверждения',readiness.unconfirmed_fields],['Конфликты',readiness.unresolved_conflicts],
  ] as const
  const blocking=Array.isArray(readiness.blocking_issues)?readiness.blocking_issues.map(record):[]
  const warnings=Array.isArray(readiness.warnings)?readiness.warnings.map(record):[]
  return <div className="readiness">
    <span className={'readiness-indicator '+(readiness.can_confirm===true?'ready':'')}><CheckCircle2 size={17}/>
      {readiness.can_confirm===true?'Готов к подтверждению':'Требуется проверка'}</span>
    {byType.map(([name,value])=>Array.isArray(value)&&value.length>0&&<p key={name}><strong>{name}</strong> · {value.map(labelField).join(', ')}</p>)}
    {blocking.length>0&&<p><strong>Блокирующие правила</strong> · {blocking.map(x=>display(x.rule_code)).join(', ')}</p>}
    {warnings.length>0&&<p><strong>Предупреждения</strong> · {warnings.map(x=>display(x.rule_code)).join(', ')}</p>}
  </div>
}
export function ValidationPanel({id,current,select}: {id:string,current:Validation,select:(cls:number)=>void}) {
  const [initial,setInitial]=useState(false)
  const api=useApi()
  const original=useQuery({queryKey:['validation',id,0],queryFn:({signal})=>api.validation(id,0,signal),enabled:initial,staleTime:Infinity})
  const data=initial?original.data:current
  return <>
    <div className="validation-mode"><Button size="small" variant={!initial?'contained':'text'} onClick={()=>setInitial(false)}>Актуальная проверка</Button>
      <Button size="small" variant={initial?'contained':'text'} onClick={()=>setInitial(true)}>Исходная ML</Button></div>
    {initial&&original.isPending?<Loading/>:initial&&original.isError?<Problem error={original.error}/>:null}
    <ul className="rules">{data?.results.map(rule=>{
      const key=display(rule.rule_code)
      const required=Array.isArray(rule.required_fields)?rule.required_fields:[]
      const jump=fields.findIndex(([name])=>required.includes(name))
      const code=display(rule.explanation)
      return <li key={key}><details><summary>
        <div><small>{key} · {rule.severity==='error'?'Ошибка':rule.severity==='warning'?'Предупреждение':'Информация'}</small>
          <strong>{ruleNames[key]??key}</strong></div>
        {key==='V012'?<span className="status muted">Отключено</span>:<Status value={display(rule.status)}/>}
      </summary>
        <div className="rule-evidence"><p>{explanations[code]??code}</p>
          {Object.keys(record(rule.evidence)).length>0&&<dl className="key-values compact">{Object.entries(record(rule.evidence)).map(([k,v])=>
            <div key={k}><dt>{labelField(k)}</dt><dd>{display(v)}</dd></div>)}</dl>}
          {jump>=0&&<Button size="small" onClick={()=>select(jump)}>К полю «{fields[jump][1]}»</Button>}</div>
      </details></li>
    })}</ul>
  </>
}
const eventNames:Record<string,string>={correction:'Исправление',validate:'Повторная валидация',confirm:'Подтверждение',reopen:'Повторное открытие',
  reconcile:'Сверка с другим прогоном',initial_automatic:'Исходная проверка',select_candidate:'Выбран кандидат',correct_value:'Значение исправлено',
  add_value:'Значение добавлено',confirm_unchanged:'Значение подтверждено',confirm_empty:'Подтверждена пустота'}
export function HistoryPanel({id}: {id:string}) {
  const api=useApi()
  const [offset,setOffset]=useState(0)
  const history=useQuery({queryKey:['history',id,offset],queryFn:({signal})=>api.history(id,offset,signal)})
  if(history.isPending)return <Loading/>
  if(history.isError)return <Problem error={history.error}/>
  const data=history.data
  return <div className="history">
    {!data.events.length&&<Empty title="Ручных действий пока нет"/>}
    <ol>{data.events.map(event=>{
      const payload=record(event.payload);const correction=record(payload.correction)
      return <li key={display(event.id)}><div className="row justify wrap">
        <strong>{eventNames[display(event.kind)]??display(event.kind)}</strong><small>Ревизия {display(event.revision)}</small></div>
        <p>{localDate(display(event.created_at))} · {display(event.operator_id)}</p>
        {correction.class_name!==undefined&&<p>{labelField(correction.class_name)} · {eventNames[display(correction.action)]}<br/>
          {display(correction.previous_value)} → <strong>{display(correction.corrected_value)}</strong></p>}
        <p className="raw-text">{display(payload.reason)}</p>
      </li>
    })}</ol>
    <h3>Запуски валидации</h3>
    <ul>{data.validations.map(v=><li key={display(v.id)}><span>Ревизия {display(v.revision)} · {eventNames[display(v.reason)]??display(v.reason)}</span>
      <small>{localDate(display(v.created_at))} · {display(v.version)}</small></li>)}</ul>
    <Pagination offset={offset} length={Math.max(data.events.length,data.validations.length)} limit={data.limit} change={setOffset}/>
  </div>
}
