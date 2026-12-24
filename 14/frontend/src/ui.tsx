import { createContext, useContext, useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { Alert, Button, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle } from '@mui/material'
import { ArrowDownToLine, FileQuestion, FileText, RefreshCw } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import type { Api } from './api'
import { activeJob, statuses } from './domain'

export const ApiContext = createContext<Api | null>(null)
export function useApi() {
  const api = useContext(ApiContext)
  if (!api) throw new Error('Api context missing')
  return api
}
export function Heading({section, title, description, actions}: {
  section?: string, title: string, description?: string, actions?: ReactNode,
}) {
  return <header className="page-heading">
    <div>{section && <p className="eyebrow">{section}</p>}<h1>{title}</h1>{description && <p>{description}</p>}</div>
    {actions && <div className="row gap">{actions}</div>}
  </header>
}
export const Loading = () => <div className="loading" role="status"><CircularProgress size={22} /> Загрузка…</div>
export function Problem({error, retry}: {error: unknown, retry?: () => void}) {
  return <Alert severity="error" action={retry && <button className="text-button" onClick={retry}><RefreshCw size={15}/> Повторить</button>}>
    {error instanceof Error ? error.message : 'Не удалось получить данные.'}
  </Alert>
}
export function Empty({title, hint, action}: {title: string, hint?: string, action?: ReactNode}) {
  return <div className="empty"><div className="empty-icon"><FileQuestion size={25}/></div><strong>{title}</strong>
    {hint && <p>{hint}</p>}{action}</div>
}
export function Status({value}: {value?: string | null}) {
  const tone = ['completed','confirmed','passed','complete'].includes(value ?? '') ? 'green'
    : ['failed','conflicting_values'].includes(value ?? '') ? 'red'
    : ['draft','pending','warning','incomplete','unresolved'].includes(value ?? '') ? 'amber'
    : value === 'processing' ? 'blue' : 'muted'
  return <span className={'status ' + tone}><i/>{value ? statuses[value] ?? value : 'Нет данных'}</span>
}
export function Pagination({offset, length, limit, change}: {offset:number,length:number,limit:number,change:(offset:number)=>void}) {
  return <div className="pagination">
    <span>{length ? 'Записи ' + (offset+1) + '–' + (offset+length) : 'Нет записей на странице'}</span>
    <div className="row gap">
      <button className="control" disabled={!offset} onClick={() => change(Math.max(0,offset-limit))}>Назад</button>
      <button className="control" disabled={length < limit} onClick={() => change(offset+limit)}>Далее</button>
    </div>
  </div>
}
export function useBlob(kind: 'image' | 'crop' | 'pdf', id?: string) {
  const api = useApi()
  const query = useQuery({queryKey: ['blob',kind,id], queryFn: ({signal}) => api.file(kind,id!,signal),
    enabled: Boolean(id), staleTime: Infinity, gcTime: 90_000, retry: false})
  const [resource,setResource] = useState<{blob: Blob, url: string}>()
  useEffect(() => {
    if (!query.data) return
    const url = URL.createObjectURL(query.data)
    setResource({blob:query.data,url})
    return () => URL.revokeObjectURL(url)
  }, [query.data])
  return {...query,url: resource && resource.blob === query.data ? resource.url : undefined}
}
export function PdfButton({id, name}: {id:string,name?:string}) {
  const [open,setOpen] = useState(false)
  const file=useBlob('pdf',open?id:undefined)
  return <><button className="control" onClick={()=>setOpen(true)}><FileText size={16}/> Исходный PDF</button>
    <Dialog open={open} onClose={()=>setOpen(false)} maxWidth="lg" fullWidth aria-labelledby="pdf-preview-title">
      <DialogTitle id="pdf-preview-title">{name??'Исходный PDF'}</DialogTitle>
      <DialogContent>{file.isError?<Problem error={file.error} retry={()=>void file.refetch()}/>:file.url?
        <iframe title="Предпросмотр исходного PDF" src={file.url} className="pdf-preview"/>:<Loading/>}</DialogContent>
      <DialogActions>{file.url&&<a href={file.url} download={name??'waybill.pdf'} className="control"><ArrowDownToLine size={16}/> Скачать PDF</a>}
        <Button onClick={()=>setOpen(false)}>Закрыть</Button></DialogActions>
    </Dialog></>
}
export const jobInterval = (status?: string | null, failures = 0) =>
  failures >= 3 || status && !activeJob(status) ? false : 2000 * (2 ** failures)
