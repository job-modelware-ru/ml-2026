import { useEffect, useRef, useState } from 'react'
import { Alert } from '@mui/material'
import { Maximize, Minus, Plus, ScanLine } from 'lucide-react'
import type { Candidate, Page } from './api'
import { record } from './api'
import { box, fields, statuses } from './domain'
import { Empty, Loading, PdfButton, Problem, useBlob } from './ui'

export function Viewer({pages,page,loadingPages,onPage,candidates,selected,onSelect,source}: {
  pages:Page[], page?:Page, loadingPages:boolean, onPage:(id:string)=>void, candidates:Candidate[],
  selected:string, onSelect:(candidate:Candidate)=>void, source:string,
}) {
  const blob=useBlob('image',page?.id)
  const [zoom,setZoom]=useState(1)
  const [pan,setPan]=useState({x:0,y:0})
  const [primary,setPrimary]=useState(true)
  const [alternatives,setAlternatives]=useState(true)
  const [broken,setBroken]=useState('')
  const [width,setWidth]=useState(1)
  const [height,setHeight]=useState(1)
  const ref=useRef<HTMLDivElement>(null)
  const drag=useRef<{x:number,y:number,offsetX:number,offsetY:number}|null>(null)
  const reset=()=>{setZoom(1);setPan({x:0,y:0})}
  useEffect(()=>{
    const node=ref.current
    if(!node)return
    const observer=new ResizeObserver(([entry])=>{setWidth(entry.contentRect.width);setHeight(entry.contentRect.height)})
    observer.observe(node)
    return()=>observer.disconnect()
  },[])
  const changeZoom=(scale:number)=>setZoom(z=>Math.max(0.5,Math.min(6,z*scale)))
  const factor=page?Math.min(Math.max(1,width-36)/page.width,Math.max(1,height-36)/page.height)*zoom:0
  return <section className="surface viewer" aria-label="Просмотр страниц">
    <div className="viewer-head"><div className="row gap"><span className="icon-tile blue"><ScanLine size={18}/></span><div><h2>Скан документа</h2>
      <p>{page?page.width+' × '+page.height+' · '+page.dpi+' DPI':loadingPages?'Загрузка страниц…':'Страницы не найдены'}</p></div></div><PdfButton id={source}/></div>
    <div className="viewer-tools">
      <div className="page-tabs" aria-label="Страницы">{pages.map((p)=>
        <button key={p.id} className={p.id===page?.id?'selected':''} type="button" aria-pressed={p.id===page?.id} onClick={()=>{onPage(p.id);reset()}}>
          {p.page_index} · {statuses[String(p.classification.page_type)]??statuses.unknown}</button>)}</div>
      <div className="zoom-tools">
        <button className="icon-button" aria-label="Уменьшить" onClick={()=>changeZoom(0.8)}><Minus size={16}/></button>
        <output aria-label="Масштаб подгонки">{Math.round(zoom*100)}%</output>
        <button className="icon-button" aria-label="Увеличить" onClick={()=>changeZoom(1.25)}><Plus size={16}/></button>
        <button className="icon-button" aria-label="Подогнать страницу" onClick={reset}><Maximize size={16}/></button>
      </div>
    </div>
    <div ref={ref} className="scan-viewport" tabIndex={0} role="region" aria-label="Полотно страницы. Стрелки перемещают скан."
      onKeyDown={event=>{
        const shift:Record<string,[number,number]>={ArrowLeft:[-24,0],ArrowRight:[24,0],ArrowUp:[0,-24],ArrowDown:[0,24]}
        const step=shift[event.key]
        if(step && event.target===event.currentTarget){event.preventDefault();setPan(p=>({x:p.x+step[0],y:p.y+step[1]}))}
      }}
      onPointerDown={event=>{
        if(event.button!==0 || (event.target as Element).closest('[data-bbox]'))return
        drag.current={x:event.clientX,y:event.clientY,offsetX:pan.x,offsetY:pan.y}
        event.currentTarget.setPointerCapture(event.pointerId)
      }}
      onPointerMove={event=>{const d=drag.current;if(d)setPan({x:d.offsetX+event.clientX-d.x,y:d.offsetY+event.clientY-d.y})}}
      onPointerUp={()=>{drag.current=null}} onPointerCancel={()=>{drag.current=null}}>
      {loadingPages?<Loading/>:!page?<Empty title="Изображение отсутствует"/>:blob.isError?<Problem error={blob.error} retry={()=>void blob.refetch()}/>:
        broken===blob.url?<Alert severity="error">Изображение повреждено.</Alert>:!blob.url?<Loading/>:
      <svg className="scan" data-testid="scan" width={page.width*factor} height={page.height*factor}
        viewBox={'0 0 '+page.width+' '+page.height} style={{transform:'translate(-50%, -50%) translate('+pan.x+'px,'+pan.y+'px)'}}
        aria-label={'Страница '+page.page_index}>
        <image href={blob.url} width={page.width} height={page.height} onError={()=>setBroken(blob.url??'')}/>
        {candidates.filter(c=>c.page_id===page.id).map(candidate=>{
          const bbox=box(candidate,page.width,page.height)
          const group=record(candidate.prediction.detection).confidence_group
          const active=selected===candidate.id
          if(!bbox || (!active && !(group==='primary'?primary:alternatives)))return null
          return <rect key={candidate.id} data-bbox={candidate.id} {...bbox} vectorEffect="non-scaling-stroke"
            role="button" tabIndex={0} aria-pressed={active} aria-label={fields[candidate.class_id]?.[1]+' · область'}
            className={'bbox '+(active?'active':group==='primary'?'primary':'alternative')}
            onClick={()=>onSelect(candidate)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();onSelect(candidate)}}}/>
        })}
      </svg>}
    </div>
    <div className="viewer-legend"><label><input type="checkbox" checked={primary} onChange={e=>setPrimary(e.target.checked)}/> <i className="legend primary"/> Основные</label>
      <label><input type="checkbox" checked={alternatives} onChange={e=>setAlternatives(e.target.checked)}/> <i className="legend alternative"/> Кандидаты</label>
      <span><i className="legend active"/> Выбранная область</span></div>
  </section>
}
