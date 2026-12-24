import { useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle } from '@mui/material'
import { Activity, ArrowDownToLine, ArrowLeft, ArrowRight, ArrowUpRight, Check, CircleAlert, ClipboardList, Clock3, FileStack, FileText, ListFilter, RefreshCw, UploadCloud } from 'lucide-react'
import type { DocumentFilters, Source } from './api'
import { activeJob, display, localDate, size } from './domain'
import { Empty, Heading, Loading, Pagination, PdfButton, Problem, Status, jobInterval, useApi } from './ui'

const uploadLink = <Button component={Link} to="/upload" variant="contained" startIcon={<UploadCloud size={19}/>}>Загрузить PDF</Button>
const limit = 20

export function Dashboard() {
  const api=useApi()
  const dashboard=useQuery({queryKey:['dashboard'],queryFn:({signal})=>api.dashboard(signal),refetchInterval:15000})
  const recent=useQuery({queryKey:['documents','recent'],queryFn:({signal})=>api.documents({limit:5},signal),refetchInterval:15000})
  const d=dashboard.data
  const metrics=[
    ['Исходные PDF',d?.documents,FileStack,'blue','/documents'],
    ['Путевые листы',d?.waybills,ClipboardList,'slate','/waybills'],
    ['Завершённые задания',d?.jobs.completed,Check,'green','/documents?processing_status=completed'],
    ['Технические ошибки',d?.jobs.failed,CircleAlert,'red','/documents?processing_status=failed'],
  ] as const
  const queue=[
    ['В очереди',d?.jobs.pending,Clock3,'muted'],
    ['Обрабатывается',d?.jobs.processing,Activity,'blue'],
    ['Завершено',d?.jobs.completed,Check,'green'],
    ['Технические ошибки',d?.jobs.failed,CircleAlert,'red'],
  ] as const
  return <>
    <Heading section="ОБЗОР" title="Обработка путевых листов" description="Загрузите PDF и откройте автоматическую сводку после обработки." actions={uploadLink}/>
    {dashboard.isError && <Problem error={dashboard.error} retry={()=>void dashboard.refetch()}/>}
    <div className="metrics">{metrics.map(([label,value,Icon,tone,url])=>
      <Link to={url} className="metric surface" key={label}>
        <div className="metric-top"><span className={'icon-tile '+tone}><Icon size={20}/></span><ArrowUpRight size={16}/></div>
        <strong>{value ?? '—'}</strong><span>{label}</span>
      </Link>)}</div>
    <div className="dashboard-grid">
      <section className="surface recent-panel">
        <div className="section-head"><div><h2>Последние документы</h2><p>Недавно загруженные исходные PDF</p></div>
          <Link className="text-button" to="/documents">Все документы <ArrowRight size={15}/></Link>
        </div>
        {recent.isPending?<Loading/>:recent.isError?<Problem error={recent.error} retry={()=>void recent.refetch()}/>:
          recent.data.items.length?<div className="table-scroll"><SourceTable rows={recent.data.items} compact/></div>:
          <Empty title="Документов пока нет" hint="Загрузите PDF, чтобы начать обработку." action={uploadLink}/>}
      </section>
      <section className="surface queue-panel">
        <div className="section-head"><div><h2>Очередь обработки</h2><p>Состояние заданий PostgreSQL</p></div></div>
        <div className="queue-list">{queue.map(([label,value,Icon,tone])=><div key={label} className="queue-row">
          <span className={'icon-tile '+tone}><Icon size={17}/></span><span>{label}</span><strong>{value ?? '—'}</strong>
        </div>)}</div>
        <Link className="queue-link text-button" to="/settings">Состояние системы <ArrowRight size={15}/></Link>
      </section>
    </div>
  </>
}

function SourceTable({rows,compact=false}:{rows:Source[],compact?:boolean}) {
  return <table><thead><tr><th>Название документа</th><th>Загружен</th><th>Обработка</th>
    {!compact&&<><th>Размер</th><th>Страниц</th><th>Листов</th><th>Прогонов</th><th>Импортов</th></>}<th aria-label="Открыть"/></tr></thead>
    <tbody>{rows.map(row=><tr key={row.id}><td><Link to={'/documents/'+row.id} className="file-title">
      <span className="icon-tile slate"><FileText size={17}/></span><span>{row.original_name}</span></Link></td>
      <td>{localDate(row.created_at)}</td><td><Status value={row.processing_status}/></td>
      {!compact&&<><td>{size(row.size_bytes)}</td><td>{row.page_count}</td><td>{row.waybill_count}</td><td>{row.run_count}</td>
      <td>{row.import_count}{(row.import_count??0)>1 && <small className="muted"> · повторный импорт</small>}</td></>}
      <td><Link to={'/documents/'+row.id} aria-label="Открыть документ" className="icon-button"><ArrowRight size={16}/></Link></td>
    </tr>)}</tbody></table>
}
function useListFilters() {
  const [params,setParams]=useSearchParams()
  const parsedOffset=Number(params.get('offset'))
  const offset=Number.isSafeInteger(parsedOffset) && parsedOffset>=0 ? parsedOffset : 0
  const set=(key:string,value:string)=>{
    const next=new URLSearchParams(params)
    if(key!=='offset') next.delete('offset')
    if(value) next.set(key,value); else next.delete(key)
    setParams(next)
  }
  const text=(key:string)=>params.get(key)??''
  const order=text('order')==='oldest'?'oldest':'newest'
  const parseDate=(key:string,end=false)=>{
    const date=new Date(text(key)+'T00:00:00')
    if(Number.isNaN(date.getTime()))return undefined
    if(end)date.setDate(date.getDate()+1)
    return date.toISOString()
  }
  const review_status=text('review_status') as DocumentFilters['review_status']
  const processing_status=text('processing_status') as DocumentFilters['processing_status']
  const filter: DocumentFilters = {limit,offset,order,review_status:review_status || undefined,processing_status:processing_status || undefined,
    has_errors:text('has_errors') ? text('has_errors')==='true' : undefined,
    vehicle_plate:text('vehicle_plate')||undefined,doc_date:text('doc_date')||undefined,
    uploaded_after:parseDate('uploaded_after'), uploaded_before:parseDate('uploaded_before',true)}
  return {filter,offset,set,text,clear:()=>setParams({})}
}
function Filters({state}:{state:ReturnType<typeof useListFilters>}) {
  const {set,text,clear}=state
  return <details className="surface filters" open>
    <summary><ListFilter size={17}/> Фильтры и сортировка</summary>
    <div className="filter-fields">
      <label>Сортировка<select aria-label="Сортировка" value={text('order')} onChange={e=>set('order',e.target.value)}><option value="">Сначала новые</option><option value="oldest">Сначала старые</option></select></label>
      <label>Обработка<select aria-label="Обработка" value={text('processing_status')} onChange={e=>set('processing_status',e.target.value)}>
        <option value="">Все задания</option><option value="pending">В очереди</option><option value="processing">В работе</option>
        <option value="completed">Завершены</option><option value="failed">Ошибки</option></select></label>
      <label>Ручная проверка<select aria-label="Ручная проверка" value={text('review_status')} onChange={e=>set('review_status',e.target.value)}><option value="">Все листы</option><option value="draft">На проверке</option><option value="confirmed">Подтверждены</option></select></label>
      <label>Ошибки<select aria-label="Ошибки" value={text('has_errors')} onChange={e=>set('has_errors',e.target.value)}><option value="">Все</option><option value="true">Есть ошибки</option><option value="false">Без ошибок</option></select></label>
      <label>Дата листа<input type="date" value={text('doc_date')} onChange={e=>set('doc_date',e.target.value)}/></label>
      <label>Госномер<form className="row gap" onSubmit={(e)=>{e.preventDefault();set('vehicle_plate',String(new FormData(e.currentTarget).get('plate')??'').trim().toUpperCase())}}>
        <input aria-label="Подтверждённый госномер" name="plate" key={text('vehicle_plate')} defaultValue={text('vehicle_plate')}/><button className="control" type="submit">Найти</button></form></label>
      <label>Загрузка с<input type="date" value={text('uploaded_after')} onChange={e=>set('uploaded_after',e.target.value)}/></label>
      <label>Загрузка до<input type="date" value={text('uploaded_before')} onChange={e=>set('uploaded_before',e.target.value)}/></label>
      <button className="text-button" onClick={clear}>Сбросить фильтры</button>
    </div>
  </details>
}
export function Documents() {
  const api=useApi();const state=useListFilters()
  const q=useQuery({queryKey:['documents',state.filter],queryFn:({signal})=>api.documents(state.filter,signal),
    refetchInterval:query=>query.state.data?.items.some(row=>activeJob(row.processing_status))?5000:false})
  return <><Heading section="РЕЕСТР" title="Исходные PDF" description="Загруженные документы, задания и версии обработки." actions={uploadLink}/>
    <Filters state={state}/>
    <section className="surface data-panel">{q.isPending?<Loading/>:q.isError?<Problem error={q.error} retry={()=>void q.refetch()}/>:
      <>{q.data.items.length?<div className="table-scroll"><SourceTable rows={q.data.items}/></div>:<Empty title="Документы не найдены" hint="Уточните фильтры или загрузите PDF."/>}
      <Pagination offset={state.offset} length={q.data.items.length} limit={limit} change={offset=>state.set('offset',String(offset))}/></>}
    </section>
  </>
}
export function DocumentPage() {
  const {id=''}=useParams();const api=useApi();const cache=useQueryClient()
  const [dialog,setDialog]=useState(false)
  const [requestKey,setRequestKey]=useState('')
  const doc=useQuery({queryKey:['document',id],queryFn:({signal})=>api.document(id,signal),
    refetchInterval:query=>jobInterval(query.state.data?.processing_status,query.state.fetchFailureCount)})
  const retry=useMutation({mutationFn:()=>api.reprocess(id,requestKey),onSuccess:async()=>{
    setDialog(false);await Promise.all([cache.invalidateQueries({queryKey:['document',id]}),cache.invalidateQueries({queryKey:['documents']}),cache.invalidateQueries({queryKey:['dashboard']})])
  }})
  if(doc.isPending)return <Loading/>
  if(doc.isError)return <Problem error={doc.error} retry={()=>void doc.refetch()}/>
  const d=doc.data
  return <>
    <p><Link className="text-button" to="/documents"><ArrowLeft size={16}/> К исходным PDF</Link></p>
    <Heading title={d.original_name} description={localDate(d.created_at)+' · '+size(d.size_bytes)+' · '+d.page_count+' стр.'}
      actions={<>{d.run_count ? <Button component={Link} to={'/documents/'+id+'/summary'} variant="contained">Открыть сводку</Button> : null}<PdfButton id={id} name={d.original_name}/><Button startIcon={<RefreshCw size={17}/>} variant="contained" onClick={()=>{retry.reset();setRequestKey(crypto.randomUUID());setDialog(true)}}>Обработать повторно</Button></>}/>
    <section className="surface data-panel">
      <div className="section-head"><div><h2>Обработка</h2><p>{d.import_count} импортов · {d.run_count} прогонов · {d.waybill_count} листов</p></div>
        <Link className="text-button" to={'/waybills?source_id='+id}>Все листы PDF <ArrowRight size={17}/></Link></div>
      <div className="table-scroll"><table><thead><tr><th>Задание</th><th>Статус</th><th>Попытки</th><th>Обновлено</th><th>Ошибка</th></tr></thead>
        <tbody>{d.jobs.map(job=><tr key={job.id}><td title={job.id}>{job.id.slice(0,8)}</td><td><Status value={job.status}/></td><td>{job.attempts}</td><td>{localDate(job.updated_at)}</td><td>{display(job.error_details?.code)}</td></tr>)}</tbody>
      </table></div>
    </section>
    <section className="surface data-panel"><div className="section-head"><div><h2>Версии обработки</h2><p>Каждый повтор создаёт отдельный прогон.</p></div></div>
      {d.runs.length? <div className="table-scroll"><table><thead><tr><th>Прогон</th><th>Создан</th><th>Статус</th><th>Пайплайн</th><th/></tr></thead>
        <tbody>{d.runs.map(run=><tr key={run.id}><td title={run.id}>{run.id.slice(0,8)}</td><td>{localDate(run.created_at)}</td><td><Status value={run.status}/></td><td>{run.pipeline_version}</td>
          <td>{run.status==='completed' && <Link className="text-button" to={'/documents/'+id+'/summary?run_id='+run.id}>Сводка прогона <ArrowRight size={16}/></Link>}</td></tr>)}</tbody></table></div>:
        <Empty title="Прогонов пока нет" hint="После захвата задания Worker здесь появится попытка обработки."/>}
    </section>
    <Dialog open={dialog} onClose={()=>!retry.isPending&&setDialog(false)} aria-labelledby="rerun-title">
      <DialogTitle id="rerun-title">Запустить повторную обработку?</DialogTitle>
      <DialogContent>Worker создаст новый ML-прогон. Предыдущие результаты и подтверждения сохранятся.
        {retry.isError&&<Problem error={retry.error}/>}</DialogContent>
      <DialogActions><Button onClick={()=>setDialog(false)} disabled={retry.isPending}>Отмена</Button>
        <Button variant="contained" disabled={retry.isPending} onClick={()=>retry.mutate()}>Запустить</Button></DialogActions>
    </Dialog>
  </>
}
export function Settings() {
  const api=useApi()
  const live=useQuery({queryKey:['health','live'],queryFn:({signal})=>api.live(signal)})
  const ready=useQuery({queryKey:['health','ready'],queryFn:({signal})=>api.ready(signal)})
  const system=useQuery({queryKey:['system'],queryFn:({signal})=>api.system(signal)})
  const docs=useQuery({queryKey:['contract'],queryFn:({signal})=>api.description(signal)})
  const d=system.data
  return <><Heading section="НАСТРОЙКИ" title="Состояние системы" description="Службы, ограничения загрузки и параметры проверки."/>
    <div className="settings-grid"><section className="surface pad"><h2>Службы</h2><dl className="key-values">
      <dt>API</dt><dd>{live.data?.status==='ok'?'Доступно':live.isError?'Недоступно':'Проверяется'}</dd>
      <dt>PostgreSQL</dt><dd>{ready.data?.database==='ok'?'Доступна':ready.isError?'Не готова':'Проверяется'}</dd>
      <dt>Worker</dt><dd>Неизвестно · отдельное состояние не передаётся через API</dd>
      <dt>Очередь</dt><dd><Link className="text-button" to="/">Сводка заданий <ArrowRight size={15}/></Link></dd>
      <dt>Версия API</dt><dd>{docs.data?.info.version??'—'}</dd><dt>Ревизия БД</dt><dd>{d?.database_revision??'—'}</dd>
      <dt>Загрузка</dt><dd>{d?size(d.max_pdf_bytes)+' · до '+d.max_pdf_pages+' страниц':'—'}</dd>
    </dl><a className="text-button" href="/api/docs"><ArrowDownToLine size={16}/> Документация API</a></section>
    <section className="surface pad"><h2>Модели последнего прогона</h2>
      {d?.model_versions.length?<dl className="key-values">{Object.entries(d.model_versions[0]).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{display(v)}</dd></div>)}</dl>:<p className="muted">Версии появятся после завершения обработки.</p>}
    </section></div>
    {system.isError&&<Problem error={system.error} retry={()=>void system.refetch()}/>}
    <section className="surface pad"><h2>{d?.validation_version??'Правила валидации'}</h2><p className="muted">Конфигурация доступна для просмотра.</p>
      {d&&<ul className="rule-config">{Object.entries(d.validation_rules).map(([k,v])=><li key={k}><details><summary>{k}</summary><pre>{JSON.stringify(v,null,2)}</pre></details></li>)}</ul>}
    </section>
  </>
}
