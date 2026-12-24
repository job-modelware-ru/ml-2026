import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, Button, LinearProgress } from '@mui/material'
import { ArrowRight, FileText, UploadCloud, X } from 'lucide-react'
import type { UploadResult } from './api'
import { size } from './domain'
import { Empty, Heading, Loading, Problem, Status, jobInterval, useApi } from './ui'

type Entry = {file:File, key:string, state:'ready'|'uploading'|'accepted'|'cancelled'|'error', progress?:number,error?:string,result?:UploadResult}

function Tracking({result}: {result:UploadResult}) {
  const api=useApi()
  const q=useQuery({queryKey:['job',result.document_job_id],queryFn:({signal})=>api.job(result.document_job_id,signal),
    retry:(count,error)=>count<2 && (!(error instanceof Error && 'status' in error) || [0,503,502,504].includes(Number(error.status))),
    retryDelay:attempt=>2000*(2**attempt),
    refetchInterval:query=>query.state.status==='error'?false:jobInterval(query.state.data?.status,query.state.fetchFailureCount)})
  return <div className="upload-result">
    {result.duplicate&&<Alert severity="warning">Этот PDF уже был загружен. Используется существующее задание.</Alert>}
    <div className="row gap wrap"><span>Задание</span> <Status value={q.data?.status}/>
      {q.isPending&&<span className="muted">Получаем состояние…</span>}
      {q.data?.status==='processing'&&<small className="muted">Первый запуск включает загрузку моделей.</small>}
      {q.data?.status==='failed'&&<small className="inline-error">Сбой обработки. Откройте карточку задания.</small>}
    </div>
    {q.isError&&<Problem error={q.error} retry={()=>void q.refetch()}/>}
    <dl className="upload-ids"><dt>Документ</dt><dd>{result.source_document_id}</dd><dt>Задание</dt><dd>{result.document_job_id}</dd></dl>
    <div className="row gap wrap"><Link className="text-button" to={'/documents/'+result.source_document_id}>Карточка документа <ArrowRight size={16}/></Link>
      {q.data?.status==='completed' && <Button component={Link} to={'/documents/'+result.source_document_id+'/summary'}
        variant="contained" endIcon={<ArrowRight size={16}/>}>Открыть сводку</Button>}</div>
  </div>
}
export function Upload() {
  const api=useApi();const cache=useQueryClient()
  const settings=useQuery({queryKey:['system'],queryFn:({signal})=>api.system(signal)})
  const [entries,setEntries]=useState<Entry[]>([])
  const [drag,setDrag]=useState(false)
  const [running,setRunning]=useState(false)
  const [notice,setNotice]=useState('')
  const aborters=useRef(new Map<string,AbortController>())
  const batch=useRef<AbortController|null>(null)
  const picker=useRef<HTMLInputElement>(null)
  useEffect(()=>()=>batch.current?.abort(),[])
  const max=settings.data?.max_pdf_bytes
  const files=(selected:FileList|null)=>{
    if(!selected)return
    if(!max){setNotice('Дождитесь загрузки серверных ограничений.');return}
    const available=Math.max(0,20-entries.length)
    setNotice(selected.length>available?'В этой очереди можно добавить до 20 файлов.':'')
    const rows=[...selected].slice(0,available).map<Entry>(file=>{
      const error = !/\.pdf$/i.test(file.name) || (file.type && file.type!=='application/pdf' && file.type!=='application/octet-stream')
        ? 'Выберите файл PDF.' : file.size>max ? 'Превышен лимит '+size(max)+'.' : file.size===0 ? 'Пустой файл.' : ''
      return {file,key:crypto.randomUUID(),state:error?'error':'ready',error:error||undefined}
    })
    setEntries(prior=>[...prior,...rows])
  }
  const update=(key:string,patch:Partial<Entry>)=>setEntries(rows=>rows.map(row=>row.key===key?{...row,...patch}:row))
  const send=async()=>{
    if(batch.current)return
    const controller=new AbortController()
    batch.current=controller;setRunning(true)
    try{
      for(const row of entries.filter(r=>r.state==='ready')){
        if(controller.signal.aborted)break
        const local=new AbortController();aborters.current.set(row.key,local)
        update(row.key,{state:'uploading',progress:undefined,error:undefined})
        try{
          const result=await api.upload(row.file,row.key,AbortSignal.any([controller.signal,local.signal]),percent=>update(row.key,{progress:percent}))
          update(row.key,{state:'accepted',result})
          void cache.invalidateQueries({queryKey:['documents']});void cache.invalidateQueries({queryKey:['dashboard']})
        }catch(e){update(row.key,{state:local.signal.aborted||controller.signal.aborted?'cancelled':'error',error:e instanceof Error?e.message:'Сбой загрузки.'})}
        finally{aborters.current.delete(row.key)}
      }
    }finally{batch.current=null;setRunning(false)}
  }
  return <><Heading section="ДОКУМЕНТЫ" title="Загрузка PDF" description="Добавьте сканы. Обработка начнётся после приёма файлов сервером."/>
    <section className={'surface dropzone '+(drag?'dragging':'')}
      onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)}
      onDrop={e=>{e.preventDefault();setDrag(false);files(e.dataTransfer.files)}}>
      <div className="drop-icon"><UploadCloud size={29}/></div>
      <h2>Перетащите PDF сюда</h2><p>{max?'До '+size(max)+' и '+settings.data?.max_pdf_pages+' страниц на файл.':'Загружаем допустимый размер и количество страниц.'}</p>
      <input ref={picker} type="file" multiple accept=".pdf,application/pdf" aria-label="Выбрать PDF" className="sr-only" tabIndex={-1}
        onChange={e=>{files(e.target.files);e.target.value=''}}/>
      <Button variant="outlined" disabled={!max} onClick={()=>picker.current?.click()}>Выбрать файлы</Button>
    </section>
    {settings.isPending&&<Loading/>}{settings.isError&&<Problem error={settings.error} retry={()=>void settings.refetch()}/>}
    {notice&&<Alert severity="warning">{notice}</Alert>}
    <section className="surface data-panel">
      <div className="section-head"><div><h2>Файлы для загрузки</h2><p>{entries.length?entries.length+' в списке':'Поддерживаются отдельные PDF и пакеты файлов'}</p></div>
        <div className="row gap wrap">{running&&<Button onClick={()=>batch.current?.abort()}>Остановить очередь</Button>}
          <Button variant="contained" startIcon={<UploadCloud size={17}/>} disabled={running||!entries.some(row=>row.state==='ready')} onClick={()=>void send()}>Загрузить</Button></div></div>
      {!entries.length?<Empty title="Файлы ещё не выбраны"/>:<ul className="upload-entries">
        {entries.map(row=><li key={row.key}>
          <div className="upload-row"><span className="icon-tile blue"><FileText size={19}/></span><div className="grow">
            <strong>{row.file.name}</strong><small>{size(row.file.size)} · {({ready:'Готов к загрузке',uploading:'Передача файла',accepted:'Принят сервером',cancelled:'Передача отменена',error:'Ошибка'})[row.state]}</small>
          </div>{row.state==='uploading'?<button className="control" onClick={()=>aborters.current.get(row.key)?.abort()}>Отменить передачу</button>:
            <>{['error','cancelled'].includes(row.state)&&!running&&row.error!=='Выберите файл PDF.'&&row.file.size>0&&row.file.size<=(max??0)&&
              <button className="control" onClick={()=>update(row.key,{state:'ready',error:undefined})}>Повторить</button>}
            <button disabled={running} className="icon-button" aria-label={'Убрать '+row.file.name} onClick={()=>setEntries(rows=>rows.filter(r=>r.key!==row.key))}><X size={18}/></button></>}</div>
          {row.state==='uploading'&&<div className="upload-progress"><LinearProgress aria-label="Передача файла" variant={row.progress===undefined?'indeterminate':'determinate'} value={row.progress}/>
            {row.progress!==undefined&&<small>{row.progress}% передачи</small>}</div>}
          {row.state==='error'&&<Alert severity="error">{row.error}</Alert>}
          {row.result&&<Tracking result={row.result}/>}
        </li>)}
      </ul>}
    </section>
  </>
}
