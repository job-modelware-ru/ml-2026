import { lazy, StrictMode, Suspense, useMemo, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { QueryClient, QueryClientProvider, useQueryClient } from '@tanstack/react-query'
import { Alert, Button, createTheme, CssBaseline, TextField, ThemeProvider } from '@mui/material'
import { ArrowRight, BarChart3, CarFront, ChevronRight, ClipboardList, FileStack, Gauge, LockKeyhole, LogOut, PanelLeftClose, PanelLeftOpen, Settings2, ShieldCheck, UploadCloud } from 'lucide-react'
import { useForm } from 'react-hook-form'
import { createApi } from './api'
import { ApiContext, Loading } from './ui'
import './styles.css'

const Dashboard = lazy(() => import('./registry').then(m => ({default:m.Dashboard})))
const Documents = lazy(() => import('./registry').then(m => ({default:m.Documents})))
const DocumentPage = lazy(() => import('./registry').then(m => ({default:m.DocumentPage})))
const Settings = lazy(() => import('./registry').then(m => ({default:m.Settings})))
const Waybills = lazy(() => import('./analytics').then(m => ({default:m.AutomaticWaybills})))
const Fleet = lazy(() => import('./analytics').then(m => ({default:m.Fleet})))
const Summary = lazy(() => import('./analytics').then(m => ({default:m.DocumentSummary})))
const Upload = lazy(() => import('./upload').then(m => ({default:m.Upload})))
const Review = lazy(() => import('./review').then(m => ({default:m.Review})))

const theme = createTheme({
  palette: {primary: {main:'#2457d4'}, background: {default:'#f4f6fa'}, text:{primary:'#172439',secondary:'#53637a'}},
  typography: {fontFamily:'Inter, "Segoe UI", system-ui, sans-serif',button:{textTransform:'none',fontWeight:650}},
  shape:{borderRadius:10},
  components:{MuiButton:{defaultProps:{disableElevation:true}},MuiTextField:{defaultProps:{size:'small'}}},
})
const client = new QueryClient({defaultOptions:{queries:{retry:false,refetchOnWindowFocus:false,staleTime:15_000}}})
const links = [
  ['/', 'Обзор', Gauge], ['/upload', 'Загрузка PDF', UploadCloud], ['/documents', 'Исходные PDF', FileStack],
  ['/waybills', 'Путевые листы', ClipboardList], ['/analytics', 'Аналитика', BarChart3],
  ['/settings', 'Состояние системы', Settings2],
] as const

function Brand() {
  return <div className="brand"><div className="brand-mark"><CarFront size={22} strokeWidth={2}/></div>
    <div><strong>Waybill Analyzer</strong><small>DIMOND MOTORS</small></div></div>
}
function Login({accept, notice}: {accept:(token:string)=>void,notice:string}) {
  const {register,handleSubmit,formState:{isSubmitting}}=useForm<{token:string}>()
  const [error,setError]=useState('')
  const submit=handleSubmit(async ({token})=>{
    setError('')
    const value=token.trim()
    if(!value) return
    try {await createApi(value,()=>{}).dashboard(); accept(value)}
    catch(e){setError(e instanceof Error ? e.message : 'Не удалось войти.')}
  })
  return <div className="login-layout">
    <aside className="login-brand">
      <Brand/>
      <div className="login-graphic" aria-hidden="true">
        <div className="login-sheet backdrop"/>
        <div className="login-sheet"><div className="lines"/><div className="lines short"/><div className="sheet-grid">
          {Array.from({length:12},(_,i)=><span key={i}/>)}</div><div className="scan-region region-one"/><div className="scan-region region-two"/>
          <div className="scan-region region-three"/></div>
        <div className="graphic-icon"><ClipboardList size={26}/></div>
      </div>
      <p className="login-description">Рабочее место оператора<br/>путевых листов</p>
    </aside>
    <main className="login-main">
      <div className="login-form">
        <div className="access-icon"><LockKeyhole size={23}/></div>
        <p className="eyebrow">ДОСТУП ОПЕРАТОРА</p>
        <h1>Вход в систему</h1>
        <p className="muted">Введите локальный токен, чтобы открыть рабочее пространство Dimond Motors.</p>
        <form onSubmit={submit}>
          {(error || notice) && <Alert severity={error ? 'error' : 'info'}>{error || notice}</Alert>}
          <TextField fullWidth required label="Токен оператора" type="password" autoComplete="off" {...register('token')}/>
          <Button type="submit" fullWidth disabled={isSubmitting} endIcon={<ArrowRight size={17}/>} variant="contained">
            {isSubmitting ? 'Проверяем доступ…' : 'Войти'}
          </Button>
        </form>
        <div className="login-note"><ShieldCheck size={19}/><span>Токен хранится только до обновления страницы или выхода.</span></div>
      </div>
    </main>
  </div>
}
function Layout({logout}: {logout:()=>void}) {
  const {pathname}=useLocation()
  const [opened,setOpened]=useState(false)
  const section=links.find(([url])=>url==='/' ? pathname==='/' : pathname.startsWith(url))?.[1] ?? 'Рабочая область'
  return <div className="shell">
    {opened && <button aria-label="Закрыть навигацию" className="backdrop-button" onClick={()=>setOpened(false)}/>}
    <aside className={'sidebar '+(opened?'opened':'')}>
      <Link to="/" className="brand-link" onClick={()=>setOpened(false)}><Brand/></Link>
      <div className="nav-heading">РАБОЧЕЕ ПРОСТРАНСТВО</div>
      <nav aria-label="Основная навигация">{links.map(([url,label,Icon])=>
        <NavLink key={url} to={url} end={url==='/'} onClick={()=>setOpened(false)}><Icon size={18}/>{label}</NavLink>)}</nav>
      <div className="sidebar-bottom"><div><ShieldCheck size={16}/> Локальный доступ</div><button onClick={logout}><LogOut size={17}/> Выйти</button></div>
    </aside>
    <div className="workspace">
      <div className="topbar"><div className="crumb"><button className="mobile-nav icon-button" aria-label="Открыть меню" onClick={()=>setOpened(!opened)}>
        {opened?<PanelLeftClose size={20}/>:<PanelLeftOpen size={20}/>}</button>
        <span className="crumb-root">Рабочее пространство</span><ChevronRight size={14}/><strong>{section}</strong></div>
        <span className="account"><span>О</span> Оператор</span>
      </div>
      <main className="content"><Suspense fallback={<Loading/>}><Routes>
        <Route path="/" element={<Dashboard/>}/>
        <Route path="/upload" element={<Upload/>}/>
        <Route path="/documents" element={<Documents/>}/>
        <Route path="/documents/:id" element={<DocumentPage/>}/>
        <Route path="/documents/:id/summary" element={<Summary/>}/>
        <Route path="/waybills" element={<Waybills/>}/>
        <Route path="/waybills/:id" element={<Review/>}/>
        <Route path="/analytics" element={<Fleet/>}/>
        <Route path="/settings" element={<Settings/>}/>
        <Route path="*" element={<Navigate to="/" replace/>}/>
      </Routes></Suspense></main>
    </div>
  </div>
}
function App() {
  const [token,setToken]=useState('')
  const [notice,setNotice]=useState('')
  const cache=useQueryClient()
  const api=useMemo(()=>createApi(token,()=>{setNotice('Сеанс завершён. Введите токен повторно.');setToken('');cache.clear()}),[token,cache])
  if(!token) return <Login notice={notice} accept={(value)=>{setNotice('');setToken(value)}}/>
  return <ApiContext.Provider value={api}><Layout logout={()=>{setToken('');setNotice('');cache.clear()}}/></ApiContext.Provider>
}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={theme}>
  <CssBaseline/><QueryClientProvider client={client}><BrowserRouter><App/></BrowserRouter></QueryClientProvider>
</ThemeProvider></StrictMode>)
