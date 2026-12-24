import { useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel, TextField } from '@mui/material'
import { ArrowLeft, ChevronRight, ClipboardCheck, History, ListChecks, RotateCcw, Save, ScanLine, ShieldCheck } from 'lucide-react'
import { ApiError, record } from './api'
import type { Candidate, CorrectionRequest, ReviewRequest, Validation } from './api'
import { display, exactInput, fields, localDate } from './domain'
import { CandidateDetails, HistoryPanel, Readiness, ValidationPanel } from './review-panels'
import { Empty, Heading, Loading, Problem, Status, useApi } from './ui'
import { Viewer } from './viewer'

const actions = [
  ['select_candidate','Выбрать кандидата'], ['confirm_unchanged','Подтвердить текущее значение'],
  ['correct_value','Исправить значение'], ['add_value','Добавить значение'], ['confirm_empty','Подтвердить пустоту'],
] as const
type EditAction=CorrectionRequest['action']
type DialogAction='validate'|'confirm'|'reopen'
type Operation={action:DialogAction,body:ReviewRequest}|{action:'edit',cls:number,body:CorrectionRequest}
const dialogs:Record<DialogAction,string>={validate:'Повторная валидация',confirm:'Подтверждение путевого листа',reopen:'Повторное открытие листа'}

export function Review() {
  const {id=''}=useParams()
  return <Workspace id={id} key={id}/>
}
function Workspace({id}: {id:string}) {
  const api=useApi();const cache=useQueryClient()
  const [selectedPage,setSelectedPage]=useState('')
  const [selectedClass,setSelectedClass]=useState(0)
  const [candidateId,setCandidateId]=useState('')
  const [action,setAction]=useState<EditAction>('correct_value')
  const [value,setValue]=useState('')
  const [reason,setReason]=useState('')
  const [entered,setEntered]=useState(false)
  const [tab,setTab]=useState<'fields'|'validation'|'history'>('fields')
  const [formError,setFormError]=useState('')
  const [resultMessage,setResultMessage]=useState('')
  const [dialog,setDialog]=useState<DialogAction|null>(null)
  const [dialogReason,setDialogReason]=useState('')
  const [day,setDay]=useState('')
  const [otherDay,setOtherDay]=useState('')
  const [ack,setAck]=useState(false)
  const [refreshing,setRefreshing]=useState(false)
  const operation=useRef<{signature:string,id:string}|null>(null)
  const fieldEditor=useRef<HTMLDivElement>(null)
  useEffect(()=>{
    if(!entered&&!reason.trim())return
    const warn=(event:BeforeUnloadEvent)=>{event.preventDefault();event.returnValue=''}
    window.addEventListener('beforeunload',warn)
    return()=>window.removeEventListener('beforeunload',warn)
  },[entered,reason])
  const waybill=useQuery({queryKey:['waybill',id],queryFn:({signal})=>api.waybill(id,signal)})
  const data=waybill.data
  const values=useQuery({queryKey:['fields',id],queryFn:({signal})=>api.fields(id,signal)})
  const check=useQuery({queryKey:['validation',id],queryFn:({signal})=>api.validation(id,undefined,signal)})
  const allPages=useQuery({queryKey:['pages',data?.source_id,data?.run_id],queryFn:({signal})=>api.pages(data!.source_id,data!.run_id,signal),
    enabled:Boolean(data),staleTime:Infinity})
  const pages=allPages.data?.filter(p=>data?.page_ids.includes(p.id))??[]
  const page=pages.find(p=>p.id===selectedPage)??pages[0]
  const candidates=values.data?.candidates??[]
  const alternatives=candidates.filter(c=>c.class_id===selectedClass)
  const candidate=alternatives.find(c=>c.id===candidateId)??alternatives[0]
  const validation=check.data
  const [fieldName,fieldTitle]=fields[selectedClass]
  const entry=record(validation?.field_review[fieldName])
  const resolution=record(values.data?.fields[fieldName])
  const confirmed=fields.filter(([name])=>record(validation?.field_review[name]).confirmation_status==='confirmed').length
  const confirmedList=Array.isArray(validation?.confirmation_readiness.warnings)
    ? validation.confirmation_readiness.warnings.map(record).map(r=>display(r.rule_code)):[]
  const currentlyConfirmed=(validation?.review_status??data?.review_status)==='confirmed'
  const confirmedAt=currentlyConfirmed ? data?.confirmed_at : undefined
  const canConfirm=validation?.confirmation_readiness.can_confirm===true
  const canEdit=Boolean(validation && !currentlyConfirmed)
  const mutate=useMutation({mutationFn:(op:Operation)=>op.action==='edit'?api.correct(id,op.cls,op.body):api.review(id,op.action,op.body),
    onSuccess:async(answer,operationSent)=>{
      operation.current=null
      cache.setQueryData(['validation',id],answer)
      setResultMessage(operationSent.action==='edit'?'Поле сохранено. Проверка обновлена.':
        operationSent.action==='confirm'?'Путевой лист подтверждён.':operationSent.action==='reopen'?'Лист открыт для исправлений.':'Проверка обновлена.')
      if(operationSent.action==='edit'){setEntered(false);setReason('');setValue('')}
      setDialog(null)
      await Promise.all([
        cache.invalidateQueries({queryKey:['waybill',id]}),cache.invalidateQueries({queryKey:['fields',id]}),
        cache.invalidateQueries({queryKey:['history',id]}),cache.invalidateQueries({queryKey:['waybills']}),
        cache.invalidateQueries({queryKey:['dashboard']}),
      ])
    },
  })
  const stale=mutate.error instanceof ApiError&&mutate.error.code==='stale_waybill_revision'
  const refresh=async()=>{
    setRefreshing(true)
    const snapshot=await Promise.all([waybill.refetch(),values.refetch(),check.refetch()])
    setRefreshing(false)
    if(snapshot.some(q=>q.isError)){setFormError('Не удалось получить актуальную версию. Черновик сохранён.');return}
    setFormError('');mutate.reset();operation.current=null
    setResultMessage('Загружена актуальная версия. Проверьте черновик перед повторным сохранением.')
  }
  const base=(why:string, extra:Partial<ReviewRequest>={}):ReviewRequest=>{
    if(!validation)throw new Error('Проверка ещё загружается.')
    if(!why.trim())throw new Error('Укажите причину действия.')
    return {expected_revision:validation.revision,operation_id:'',reason:why.trim(),...extra}
  }
  const submit=(op:Operation)=>{
    const signature=JSON.stringify(op)
    if(operation.current?.signature!==signature)operation.current={signature,id:crypto.randomUUID()}
    mutate.mutate({...op,body:{...op.body,operation_id:operation.current.id}} as Operation)
  }
  const choose=(cls:number,selection?:Candidate)=>{
    if(cls!==selectedClass && (entered||reason.trim()) && !window.confirm('Перейти к другому полю и отменить несохранённый ввод?'))return
    if(cls!==selectedClass) {
      setEntered(false);setReason('');setValue('');setAction('correct_value');setFormError('')
    }
    const match=selection??candidates.find(c=>c.class_id===cls&&c.page_id===page?.id)??candidates.find(c=>c.class_id===cls)
    setSelectedClass(cls);setCandidateId(match?.id??'');setTab('fields')
    if(match){setSelectedPage(match.page_id);if(selection)setAction('select_candidate')}
    window.requestAnimationFrame(()=>fieldEditor.current?.scrollIntoView({block:'nearest'}))
  }
  const open=(kind:DialogAction)=>{
    mutate.reset();setFormError('');setDialogReason('');setDay('');setOtherDay('');setAck(false);setDialog(kind)
  }
  const saveField=()=>{
    setFormError('');setResultMessage('')
    try {
      const body:CorrectionRequest={...base(reason),action}
      if(action==='select_candidate'){
        if(!candidate||record(candidate.prediction.normalization).normalized_value==null)throw new Error('Выберите кандидата с нормализованным значением.')
        body.selected_candidate_id=candidate.id
      }else if(action==='confirm_unchanged'){
        const current=entry.effective_value
        if(typeof current!=='number'&&typeof current!=='string')throw new Error('В текущей версии значения нет.')
        body.value=current
      }else if(action==='correct_value'||action==='add_value'){
        body.value=exactInput(selectedClass,entered?value:display(entry.effective_value)==='—'?'':display(entry.effective_value))
      }
      submit({action:'edit',cls:selectedClass,body})
    }catch(error){setFormError((error as Error).message)}
  }
  const saveDialog=()=>{
    if(!dialog)return
    setFormError('');setResultMessage('')
    try {
      const extra:Partial<ReviewRequest>={}
      if(dialog==='validate' && day!==''){
        const offset=day==='other'?otherDay:day
        if(!/^\d+$/.test(offset)||Number(offset)>366)throw new Error('Укажите целое число суток от 0 до 366.')
        extra.confirmed_return_day_offset=Number(offset)
      }
      if(dialog==='confirm'&&ack)extra.acknowledge_warnings=confirmedList
      submit({action:dialog,body:base(dialogReason,extra)})
    }catch(error){setFormError((error as Error).message)}
  }

  if(!data&&waybill.isPending)return <Loading/>
  if(!data)return <Problem error={waybill.error} retry={()=>void waybill.refetch()}/>
  const blockers=stale&&<Alert severity="warning" action={<Button disabled={refreshing} onClick={()=>void refresh()}>
    Загрузить актуальную версию</Button>}>Лист изменился. Черновик ввода сохранён. Повторите действие после проверки.</Alert>
  const mutationError=mutate.isError&&!stale&&<Problem error={mutate.error}/>
  const v3=validation?.results.find(r=>r.rule_code==='V003')
  return <>
    <p className="back-link"><Link className="text-button" to="/waybills"><ArrowLeft size={16}/> К путевым листам</Link></p>
    <Heading section="РУЧНАЯ ПРОВЕРКА" title={'Путевой лист '+id.slice(0,8)}
      description={'Ревизия '+(validation?.revision??data.revision)+' · '+localDate(data.updated_at)}
      actions={<><Status value={validation?.review_status??data.review_status}/>
        <Button startIcon={<RotateCcw size={16}/>} variant="outlined" disabled={!canEdit||stale}
          onClick={()=>open('validate')}>Перепроверить</Button>
        {currentlyConfirmed?<Button variant="outlined" startIcon={<History size={17}/>} onClick={()=>open('reopen')}>Открыть для исправления</Button>:
          <Button variant="contained" disabled={!canConfirm||stale} startIcon={<ShieldCheck size={17}/>} onClick={()=>open('confirm')}>Подтвердить лист</Button>}</>}/>
    {confirmedAt&&<Alert severity="success">Путевой лист подтверждён. {localDate(confirmedAt)} · {data.confirmed_by}</Alert>}
    {!dialog&&blockers}{!dialog&&mutationError}
    {resultMessage&&!(confirmedAt&&resultMessage==='Путевой лист подтверждён.')&&<Alert severity="success">{resultMessage}</Alert>}
    {allPages.isError&&<Problem error={allPages.error} retry={()=>void allPages.refetch()}/>}
    <div className="review-grid">
      <Viewer pages={pages} page={page} loadingPages={allPages.isPending} onPage={setSelectedPage} candidates={candidates} selected={candidate?.id??''}
        onSelect={c=>choose(c.class_id,c)} source={data.source_id}/>
      <section className="surface review-panel">
        <div className="review-top"><div className="row gap"><span className="icon-tile blue"><ClipboardCheck size={18}/></span>
          <div><h2>Проверка полей</h2><p>{confirmed} из 10 подтверждены</p></div></div>
          <div className="mini-progress" aria-label="Подтверждённые поля" role="progressbar" aria-valuenow={confirmed} aria-valuemax={10} aria-valuemin={0}>
            <span style={{width:confirmed*10+'%'}}/></div></div>
        <div className="review-tabs" aria-label="Раздел проверки">
          <button aria-pressed={tab==='fields'} onClick={()=>setTab('fields')}><ScanLine size={16}/> Поля</button>
          <button aria-pressed={tab==='validation'} onClick={()=>setTab('validation')}><ListChecks size={16}/> Валидация</button>
          <button aria-pressed={tab==='history'} onClick={()=>setTab('history')}><History size={16}/> История</button>
        </div>
        <div className="review-body">
          {(values.isPending||check.isPending)&&<Loading/>}
          {values.isError&&<Problem error={values.error} retry={()=>void values.refetch()}/>}
          {check.isError&&<Problem error={check.error} retry={()=>void check.refetch()}/>}
          {tab==='fields'&&<><ul className="field-list">{fields.map(([name,title],cls)=>{
            const info=record(validation?.field_review[name])
            const res=record(values.data?.fields[name])
            const pending=info.confirmation_status!=='confirmed'&&info.confirmation_status!=='confirmed_empty'
            const shown=info.confirmation_status==='confirmed_empty'?'Пустота подтверждена':display(info.effective_value)
            return <li key={name}><button aria-expanded={selectedClass===cls} onClick={()=>choose(cls)}>
              <span><strong>{title}</strong><small>{shown==='—'?(res.state==='missing'?'Нет детекций':'Требуется проверка'):shown+(pending?' · предварительно':'')}</small></span>
              <span className="row gap">{info.confirmation_status==='confirmed'&&<span className="field-check"><ShieldCheck size={16}/></span>}
                {res.state==='conflicting_values'&&pending&&<span className="field-conflict">Расхождение</span>}<ChevronRight size={17}/></span>
            </button></li>
          })}</ul>
          <div ref={fieldEditor} className="field-editor">
            <h3>{fieldTitle}</h3>
            <div className="field-summary"><span>Состояние поля</span><Status value={display(entry.confirmation_status)==='—'?'unconfirmed':display(entry.confirmation_status)}/></div>
            {resolution.state==='conflicting_values'&&<Alert severity="warning">Кандидаты содержат разные значения. Сверьте их со сканом.</Alert>}
            {alternatives.length?<div className="alternatives" aria-label="Кандидаты">{alternatives.map((c,index)=>
              <button key={c.id} aria-pressed={c.id===candidate?.id} onClick={()=>choose(selectedClass,c)}>
                <span>Кандидат {index+1} · стр. {pages.find(p=>p.id===c.page_id)?.page_index??'—'}</span>
                <small>{display(record(c.prediction.normalization).normalized_value)}</small>
              </button>)}</div>:<Empty title="Нет детекций для этого поля" hint="Можно добавить значение вручную по скану."/>}
            {candidate&&<CandidateDetails candidate={candidate} pageIndex={pages.find(p=>p.id===candidate.page_id)?.page_index}/>}
            {canEdit&&<form className="edit-form" onSubmit={(e)=>{e.preventDefault();saveField()}}>
              <label>Действие<select aria-label="Действие" value={action} onChange={e=>{setAction(e.target.value as EditAction);setFormError('')}}>
                {actions.map(([key,label])=><option key={key} value={key} disabled={key==='select_candidate'&&(!candidate||record(candidate.prediction.normalization).normalized_value==null)}>
                  {label}</option>)}</select></label>
              {(action==='correct_value'||action==='add_value')&&<label>Значение поля<input
                type={selectedClass===0?'date':[6,7].includes(selectedClass)?'time':'text'}
                inputMode={[3,4].includes(selectedClass)?'numeric':[5,8].includes(selectedClass)?'decimal':undefined}
                value={entered?value:action==='add_value'?'':entry.effective_value==null?'':display(entry.effective_value)}
                onChange={e=>{setEntered(true);setValue(e.target.value)}}/></label>}
              <label>Причина<input value={reason} onChange={e=>setReason(e.target.value)} maxLength={512} required placeholder="Например, сверено с исходной страницей"/></label>
              {!dialog&&formError&&<Alert severity="error">{formError}</Alert>}
              <div className="row gap wrap"><Button type="submit" variant="contained" disabled={mutate.isPending||stale} startIcon={<Save size={16}/>}>Сохранить поле</Button>
                <Button type="button" disabled={mutate.isPending} onClick={()=>{setValue('');setReason('');setEntered(false);setFormError('');setAction('correct_value')}}>Отменить ввод</Button></div>
            </form>}
          </div></>}
          {tab==='validation'&&validation&&<><Readiness v={validation}/><ValidationPanel id={id} current={validation} select={choose}/></>}
          {tab==='history'&&<HistoryPanel id={id}/>}
        </div>
        {validation&&tab==='fields'&&<div className="review-footer"><span>{canConfirm?'Готов к подтверждению':'Требуется ручная проверка'}</span>
          <button className="text-button" onClick={()=>setTab('validation')}>Результаты <ChevronRight size={15}/></button></div>}
      </section>
    </div>
    <Dialog open={dialog!==null} onClose={()=>!mutate.isPending&&setDialog(null)} fullWidth maxWidth="sm" aria-labelledby="review-dialog-title">
      <DialogTitle id="review-dialog-title">{dialog&&dialogs[dialog]}</DialogTitle>
      <DialogContent className="dialog-content">
        {dialog==='confirm'&&validation&&<><p>Проверьте сводку перед подтверждением ревизии {validation.revision}.</p>
          <Readiness v={validation}/>{confirmedList.length>0&&<FormControlLabel control={<Checkbox checked={ack} onChange={e=>setAck(e.target.checked)}/>} label={'Ознакомился с предупреждениями · '+confirmedList.join(', ')}/>}</>}
        {dialog==='reopen'&&<p>Статус изменится на черновик. Предыдущее подтверждение и история сохранятся.</p>}
        {dialog==='validate'&&<><p>Сервер применит утверждённые правила к текущим полям без повторного запуска моделей.</p>
          {v3&&v3.status!=='passed'&&<Alert severity="info">V003 · проверьте время выезда и возвращения</Alert>}
          <label>День возвращения<select aria-label="День возвращения" value={day} onChange={e=>setDay(e.target.value)}>
            <option value="">Не менять подтверждение</option><option value="0">Тот же день</option><option value="1">Следующие сутки</option><option value="other">Другое смещение</option></select></label>
          {day==='other'&&<TextField label="Смещение в сутках" value={otherDay} onChange={e=>setOtherDay(e.target.value)}/>}</>}
        <TextField fullWidth required label="Причина действия" value={dialogReason} onChange={e=>setDialogReason(e.target.value)} slotProps={{htmlInput:{maxLength:512}}}/>
        {formError&&<Alert severity="error">{formError}</Alert>}{blockers}{mutationError}
      </DialogContent>
      <DialogActions><Button disabled={mutate.isPending} onClick={()=>setDialog(null)}>Отмена</Button>
        <Button variant="contained" disabled={mutate.isPending||stale||dialog==='confirm'&&!canConfirm} onClick={saveDialog}>
          {dialog==='reopen'?'Открыть':dialog==='validate'?'Перепроверить':'Подтвердить'}</Button></DialogActions>
    </Dialog>
  </>
}
