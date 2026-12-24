import { useState } from 'react'
import { Link, useLocation, useParams, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { Alert, Button } from '@mui/material'
import { ArrowLeft, ArrowRight, BarChart3, CalendarDays, FileStack } from 'lucide-react'
import type { AnalyticValue, AnalyticsFilters, AutomaticBill, Metric, Overview, Vehicle } from './api'
import { localDate, ruleNames } from './domain'
import { Empty, Heading, Loading, PdfButton, Problem, Status, useApi } from './ui'

const labels: Record<string,string> = {
  reported_distance_km:'Указанный пробег', calculated_distance_km:'Расчётный пробег',
  reported_working_minutes:'Время в наряде', calculated_duration_minutes:'Интервал по времени',
  average_distance_km:'Средний пробег', average_working_minutes:'Среднее время',
  complete:'Полные данные', partial:'Частичные данные', unresolved:'Не разрешено', unavailable:'Нет результата',
  unresolved_grouping:'Группировка не разрешена', unidentified_vehicle:'Автомобиль не определён',
  potential_duplicate:'Возможный дубль', negative_odometer_difference:'Одометр уменьшился',
  odometer_unavailable:'Недостаточно данных одометра', time_missing_or_unresolved:'Недостаточно данных о времени',
  possible_midnight_crossing:'Возможен переход через полночь', equal_times_ambiguous:'Время выезда и возвращения совпало',
  return_day_context_conflicts:'День возвращения противоречит времени', return_day_context_invalid:'День возвращения не определён',
  missing:'Не распознано', conflicting_values:'Кандидаты конфликтуют', ambiguous:'Неоднозначно',
  conflict:'Неоднозначно', confirmed_empty:'Подтверждена пустота',
  multiple_candidates:'Несколько кандидатов', single_candidate:'Условие выбора не выполнено',
  normalized:'Нормализовано', computed:'Рассчитано', confirmed:'Подтверждено оператором',
  resolver:'Автоматический выбор', operator:'Подтверждение оператора', calculation:'Расчёт',
}
const text = (key?: string | null) => key ? labels[key] ?? key : 'Не распознано'
const units = (name:string) => name.endsWith('_km') ? 'км' : 'мин'
const numeric = (value:string) => {
  const [whole,fraction]=value.split('.')
  const grouped=whole.replace(/\B(?=(\d{3})+(?!\d))/g,' ')
  return fraction===undefined?grouped:grouped+','+fraction
}
const period = (start?:string|null,end?:string|null) => start ? (start===end?localDate(start,false):localDate(start,false)+' — '+localDate(end,false)) : 'Не распознан'
const russianCount = new Intl.PluralRules('ru')
const billCount = (n:number) => {
  const form = russianCount.select(n)
  return `${n} ${form === 'one' ? 'лист' : form === 'few' ? 'листа' : 'листов'}`
}

export function ValueDisplay({item}: {item?:AnalyticValue}) {
  if (!item) return <span className="muted">Не распознано</span>
  const uncertain = ['ambiguous','conflict'].includes(item.status)
  const detail = item.value!=null ? text(item.status)
    : item.recognized ? 'Есть распознанный текст · '+text(item.reason) : item.reason ? text(item.reason) : ''
  return <span className={uncertain?'uncertain-value':''}>
    {item.value!=null?item.value:uncertain?'Неоднозначно':item.status==='confirmed_empty'?'Подтверждена пустота':'Не распознано'}
    {detail&&<small className="table-detail" title={detail}>{detail}</small>}
  </span>
}
export function MetricDisplay({metric,name}: {metric:Metric,name:string}) {
  return <div className="analytic-metric">
    <strong>{metric.value===null?'Не распознано':numeric(metric.value)+' '+units(name)}</strong>
    <small>{text(metric.status)} · учтено {metric.included} из {metric.total}</small>
    {metric.preliminary && metric.value!==null && <small className="metric-preliminary">Предварительно</small>}
    {(metric.excluded>0||Object.keys(metric.provenance).length>0)&&<details><summary>Состав расчёта</summary>
      {Object.entries(metric.provenance).map(([k,v])=><small key={k}>{text(k)} · {v}</small>)}
      {Object.entries(metric.exclusion_reasons).map(([k,v])=><small key={k}>{text(k)} · {v}</small>)}
    </details>}
  </div>
}
function MetricCards({metrics}: {metrics:Overview['metrics']}) {
  return <div className="metrics summary-metrics">{Object.entries(metrics).map(([name,metric])=>
    <div key={name} className="surface summary-card"><span>{text(name)}</span><MetricDisplay name={name} metric={metric}/></div>)}</div>
}
function DayChart({days}: {days:Overview['days']}) {
  if(!days.length)return <Empty title="Данные по дням недоступны" hint="Для разбивки нужна дата путевого листа."/>
  const max=Math.max(0,...days.flatMap(day=>['reported_distance_km','calculated_distance_km']
    .map(key=>Number(day.metrics[key]?.value??0))))
  return <div className="day-chart">
    <div className="chart-legend"><span>Указанный</span><span>Расчётный</span></div>
    {days.map(day=><div className="day-row" key={day.date}>
      <strong>{localDate(day.date,false)}</strong>
      {['reported_distance_km','calculated_distance_km'].map((key,i)=>{
        const metric=day.metrics[key]
        return <div key={key} className={'day-series series-'+i}>
          <div className="chart-track" aria-hidden="true"><div style={{width:Math.max(0,(max?Number(metric.value??0)/max:0)*100)+'%'}}/></div>
          <span>{metric.value===null?'—':numeric(metric.value)+' км'} <small>({metric.included}/{metric.total})</small></span>
        </div>
      })}
    </div>)}
  </div>
}
function OverviewPanels({data}: {data:Overview}) {
  const c=data.completeness
  return <>
    <MetricCards metrics={data.metrics}/>
    <div className="dashboard-grid summary-panels">
      <section className="surface"><div className="section-head"><div className="row gap"><span className="icon-tile blue"><CalendarDays size={18}/></span><div>
        <h2>Пробег по дням</h2><p>{period(data.period.start,data.period.end)}</p></div></div></div>
        <DayChart days={data.days}/></section>
      <section className="surface"><div className="section-head"><div><h2>Полнота распознавания</h2><p>{text(data.status)}</p></div></div>
        <dl className="key-values summary-facts">
          <dt>Листы</dt><dd>{data.waybills}</dd><dt>Известные поля</dt><dd>{c.known} из {c.expected}</dd>
          <dt>Отсутствующие</dt><dd>{c.missing}</dd><dt>Неоднозначные</dt><dd>{c.ambiguous}</dd>
          <dt>Ранее подтверждённые поля</dt><dd>{c.confirmed}</dd><dt>Расхождения</dt><dd>{data.discrepancies}</dd>
          <dt>Группы с неоднозначностью или пропусками</dt><dd>{data.unresolved_groups}</dd>
          <dt>Листы без автомобиля</dt><dd>{data.unidentified_waybills}</dd><dt>Листы без даты</dt><dd>{data.undated_waybills}</dd>
          <dt>Листы с признаком дубля</dt><dd>{data.potential_duplicates}</dd>
        </dl></section>
    </div>
  </>
}
const columns = [
  ['doc_date','Дата'],['vehicle_model','Марка и модель'],['vehicle_plate','Госномер'],['driver_name','Водитель'],
  ['odometer_start','Одометр при выезде'],['odometer_end','Одометр при возвращении'],
  ['reported_distance_km','Указанный пробег'],['calculated_distance_km','Расчётный пробег'],
  ['departure_time','Выезд'],['return_time','Возвращение'],
  ['reported_working_minutes','Время в наряде'],['calculated_duration_minutes','Интервал, мин'],
]
function BillTable({rows,showSource=false}: {rows:AutomaticBill[],showSource?:boolean}) {
  if(!rows.length)return <Empty title="Путевые листы не найдены"/>
  return <div className="table-scroll"><table className="analytic-table">
    <thead><tr>{showSource&&<th>Источник</th>}{columns.map(([key,label])=><th key={key}>{label}</th>)}<th>Проверки</th></tr></thead>
    <tbody>{rows.map(bill=><tr key={bill.id}>
      {showSource&&<td><Link className="text-button" to={'/documents/'+bill.source_id+'/summary'}>Сводка PDF <ArrowRight size={14}/></Link></td>}
      {columns.map(([key])=><td key={key}><ValueDisplay item={bill.fields[key]??bill.quantities[key]}/></td>)}
      <td><details><summary>Бизнес-проверки</summary>
        <div className="bill-checks">
          {bill.exclusions.map(reason=><div className="metric-preliminary" key={reason}>{text(reason)}</div>)}
          {bill.checks.map(check=><div key={check.rule_code}>
            <strong>{check.rule_code} · {ruleNames[check.rule_code]??check.rule_code}</strong>
            <Status value={check.status}/><small>{text(check.explanation)}</small>
          </div>)}
        </div></details></td>
    </tr>)}</tbody>
  </table></div>
}
function VehicleTable({items}: {items:Vehicle[]}) {
  if(!items.length)return <Empty title="Однозначные госномера не найдены" hint="Строки автопарка появляются после определения госномеров."/>
  return <div className="table-scroll"><table className="analytic-table"><thead><tr>
    <th>Госномер и модель</th><th>Листы / даты</th><th>Период</th>
    {Object.keys(items[0].metrics).map(key=><th key={key}>{text(key)}</th>)}
    <th>Расхождения</th><th>Пропущенные значения</th><th>Неоднозначные листы</th>
  </tr></thead><tbody>{items.map(car=><tr key={car.plate}>
    <td><strong>{car.plate}</strong><small className="table-detail">{car.models.join(', ')||'Модель не распознана'}</small></td>
    <td>{car.waybills} / {car.represented_dates}</td><td>{period(car.period.start,car.period.end)}</td>
    {Object.entries(car.metrics).map(([key,metric])=><td key={key}><MetricDisplay name={key} metric={metric}/></td>)}
    <td>{car.discrepancies}</td><td>{car.missing_values}</td><td>{car.ambiguous_waybills}</td>
  </tr>)}</tbody></table></div>
}
export function DocumentSummary() {
  const {id=''}=useParams()
  const [params]=useSearchParams()
  const run=params.get('run_id')||undefined
  const api=useApi()
  const q=useQuery({queryKey:['summary',id,run],queryFn:({signal})=>api.documentSummary(id,run,signal),
    refetchInterval:query=>['pending','processing'].includes(query.state.data?.source.processing_status??'')?3000:false})
  if(q.isPending)return <Loading/>
  if(q.isError)return <Problem error={q.error} retry={()=>void q.refetch()}/>
  const d=q.data
  const active=['pending','processing'].includes(d.source.processing_status??'')
  return <>
    <p className="back-link"><Link className="text-button" to={'/documents/'+id}><ArrowLeft size={16}/> Карточка документа</Link></p>
    <Heading section="РЕЗУЛЬТАТ ОБРАБОТКИ" title="Автоматическая сводка" description={d.source.original_name}
      actions={<><PdfButton id={id} name={d.source.original_name}/><Button component={Link} to={'/analytics?source_id='+id} variant="outlined">Аналитика по PDF</Button></>}/>
    <div className="surface summary-banner"><div className="row gap"><span className="icon-tile blue"><FileStack size={20}/></span><div>
      <strong>{d.source.page_count} стр. · {billCount(d.summary.waybills)}</strong><small>{period(d.summary.period.start,d.summary.period.end)}</small></div></div>
      <div><strong>{text(d.summary.status)}</strong><small>Статус полноты данных</small></div>
      <div><strong>{d.grouping_counts.incomplete??0} неполных · {d.grouping_counts.ambiguous??0} неоднозначных</strong>
        <small>{d.grouping_counts.unknown??0} групп с неопределённой стороной</small></div></div>
    {d.historical&&<Alert severity="info" action={<Link className="text-button" to={'/documents/'+id+'/summary'}>Текущий прогон</Link>}>Исторический ML-прогон.</Alert>}
    {(d.source.import_count??0)>1&&<Alert severity="info">Повторные импорты этого PDF учитываются как один исходный документ.</Alert>}
    {!d.historical&&(active||d.source.processing_status==='failed')&&<Alert severity={active?'info':'warning'}>
      {active?'Задание выполняется.':'Последнее задание завершилось ошибкой.'} {d.processing_run_id?'Показан последний успешный прогон.':''}</Alert>}
    {!d.processing_run_id?<Empty title="Сводка пока недоступна" hint="Она появится после успешного прогона."/>:<>
      <Alert severity="info">В сводке используются предварительные машинные значения и ранее подтверждённые поля с указанием источника.</Alert>
      <OverviewPanels data={d.summary}/>
      <section className="surface data-panel"><div className="section-head"><div><h2>Автомобили</h2>
        <p>Марки: {d.vehicle_models.join(', ')||'не распознаны'} · Госномера: {d.plates.join(', ')||'не распознаны'}</p></div></div>
        <VehicleTable items={d.vehicles}/></section>
      <section className="surface data-panel"><div className="section-head"><h2>Путевые листы</h2></div><BillTable rows={d.waybills}/></section>
    </>}
  </>
}
function useFilters() {
  const [params,setParams]=useSearchParams()
  const pick=(key:string)=>params.get(key)||undefined
  const query:AnalyticsFilters={date_from:pick('date_from'),date_to:pick('date_to'),vehicle_model:pick('vehicle_model'),
    vehicle_plate:pick('vehicle_plate'),source_id:pick('source_id')}
  return {query,apply:(values:Record<string,string>)=>setParams(values)}
}
function FilterForm({query,apply}: {query:AnalyticsFilters,apply:(v:Record<string,string>)=>void}) {
  const api=useApi()
  const docs=useQuery({queryKey:['documents','analytics-filters'],queryFn:({signal})=>api.documents({limit:100},signal)})
  const [error,setError]=useState('')
  const [selectedSource,setSelectedSource]=useState(query.source_id??'')
  return <form className="surface filters analytics-filter" key={JSON.stringify(query)} onSubmit={e=>{
    e.preventDefault()
    const form=new FormData(e.currentTarget)
    const values=Object.fromEntries([...form.entries()].map(([key,value])=>[key,String(value).trim()]).filter(([,v])=>v))
    if(values.date_from&&values.date_to&&values.date_from>values.date_to){setError('Конец периода раньше начала.');return}
    setError('');apply(values)
  }}>
    <div className="filter-fields">
      <label>Дата с<input name="date_from" type="date" defaultValue={query.date_from??''}/></label>
      <label>Дата по<input name="date_to" type="date" defaultValue={query.date_to??''}/></label>
      <label>Марка и модель<input name="vehicle_model" defaultValue={query.vehicle_model??''} maxLength={128}/></label>
      <label>Госномер<input name="vehicle_plate" defaultValue={query.vehicle_plate??''} maxLength={24}/></label>
      <label>Исходный PDF<select name="source_id" aria-label="Исходный PDF" value={selectedSource} onChange={e=>setSelectedSource(e.target.value)}>
        <option value="">Все документы</option>
        {query.source_id&&!docs.data?.items.some(d=>d.id===query.source_id)&&<option value={query.source_id}>Выбранный документ</option>}
        {docs.data?.items.map(doc=><option key={doc.id} value={doc.id}>{doc.original_name}</option>)}
      </select></label>
      <Button type="submit" variant="contained">Применить</Button><Button onClick={()=>{setError('');apply({})}}>Сбросить</Button>
    </div>
    {error&&<Alert severity="warning">{error}</Alert>}
  </form>
}
export function Fleet() {
  const {query,apply}=useFilters()
  const {search}=useLocation()
  const api=useApi()
  const report=useQuery({queryKey:['analytics','overview',query],queryFn:({signal})=>api.fleet(query,signal)})
  const cars=useQuery({queryKey:['analytics','vehicles',query],queryFn:({signal})=>api.vehicles(query,signal)})
  return <>
    <Heading section="АВТОПАРК" title="Аналитика" description="Пробег, время и расхождения по последним успешным прогонам."/>
    <FilterForm key={JSON.stringify(query)} query={query} apply={apply}/>
    {report.isPending?<Loading/>:report.isError?<Problem error={report.error} retry={()=>void report.refetch()}/>:
      <><div className="surface summary-banner"><div className="row gap"><span className="icon-tile blue"><BarChart3 size={20}/></span><div>
        <strong>{report.data.documents} PDF · {billCount(report.data.waybills)}</strong><small>{text(report.data.status)}</small></div></div>
        <Link className="text-button" to={'/waybills'+search}>Открыть листы <ArrowRight size={16}/></Link>
      </div><OverviewPanels data={report.data}/></>}
    <section className="surface data-panel"><div className="section-head"><h2>Пробег и время по автомобилям</h2></div>
      {cars.isPending?<Loading/>:cars.isError?<Problem error={cars.error} retry={()=>void cars.refetch()}/>:<VehicleTable items={cars.data.items}/>}
    </section>
  </>
}
export function AutomaticWaybills() {
  const {query,apply}=useFilters()
  const [offset,setOffset]=useState(0)
  const api=useApi()
  const q=useQuery({queryKey:['analytics','waybills',query,offset],queryFn:({signal})=>api.analyticBills(query,offset,signal)})
  return <>
    <Heading section="РЕЕСТР" title="Путевые листы" description="Результаты последних успешных прогонов по исходным PDF."/>
    <FilterForm key={JSON.stringify(query)} query={query} apply={values=>{setOffset(0);apply(values)}}/>
    <section className="surface data-panel">{q.isPending?<Loading/>:q.isError?<Problem error={q.error} retry={()=>void q.refetch()}/>:
      <><BillTable rows={q.data.items} showSource/><div className="pagination"><span>Всего листов: {q.data.total}</span><div className="row gap">
        <button className="control" disabled={!offset} onClick={()=>setOffset(offset-20)}>Назад</button>
        <button className="control" disabled={offset+20>=q.data.total} onClick={()=>setOffset(offset+20)}>Далее</button>
      </div></div></>}
    </section>
  </>
}
