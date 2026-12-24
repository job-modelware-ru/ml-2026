import type { components, paths } from './openapi'

type Schemas = components['schemas']
export type Source = Schemas['SourceView']
export type DocumentDetails = Schemas['DocumentView']
export type Job = Schemas['JobView']
export type Waybill = Schemas['WaybillView']
export type Page = Schemas['PageView']
export type Candidate = Schemas['CandidateView']
export type ReviewRequest = Schemas['ReviewRequest']
export type CorrectionRequest = Schemas['CorrectionRequest']
export type Validation = Schemas['ValidationView']
export type UploadResult = Schemas['UploadResult']
export type AutomaticBill = Schemas['Bill']
export type AnalyticValue = Schemas['Value']
export type Metric = Schemas['Metric']
export type Overview = Schemas['Overview']
export type Vehicle = Schemas['Vehicle']
export type AnalyticsFilters = NonNullable<paths['/api/analytics/overview']['get']['parameters']['query']>
export type DocumentFilters = NonNullable<paths['/api/documents']['get']['parameters']['query']>
export type WaybillFilters = NonNullable<paths['/api/waybills']['get']['parameters']['query']>
type Query = Record<string, string | number | boolean | null | undefined>

const errors: Record<string, string> = {
  operator_auth_required: 'Токен отклонён. Введите действующий токен оператора.',
  operator_auth_unconfigured: 'Авторизация на сервере ещё не настроена.',
  invalid_request: 'Проверьте введённые данные.',
  invalid_review_input: 'Значение не соответствует формату поля или выбранному действию.',
  stale_waybill_revision: 'Лист изменился с момента открытия. Загрузите актуальную версию и проверьте свой черновик.',
  waybill_not_ready: 'Лист ещё не готов к подтверждению.',
  not_pdf: 'Файл не является PDF.',
  file_size_limit: 'Файл превышает лимит загрузки.',
  page_count_limit: 'В PDF слишком много страниц.',
  encrypted_pdf: 'PDF защищён паролем.',
  storage_space_limit: 'Недостаточно места для загрузки.',
  storage_unavailable: 'Файловое хранилище недоступно.',
  database_unavailable: 'PostgreSQL временно недоступна.',
  record_or_artifact_not_found: 'Запись или файл отсутствует.',
}

export class ApiError extends Error {
  constructor(public status: number, public code: string) {
    super(errors[code] ?? ({
      401: 'Требуется авторизация.', 403: 'Доступ запрещён.',
      409: 'Операцию нельзя применить к текущему состоянию.',
      413: 'Файл превышает лимит загрузки.', 415: 'Поддерживаются только файлы PDF.',
      422: 'Сервер отклонил данные. Проверьте формат.',
      503: 'Сервис временно недоступен.',
      0: code === 'timeout' ? 'Сервер не ответил вовремя.' : 'Нет связи с приложением.',
    }[status] ?? 'Не удалось выполнить запрос.'))
  }
}

function failure(status: number, data: unknown) {
  const detail = record(record(data).detail)
  return new ApiError(status, typeof detail.code === 'string' ? detail.code : 'http_error')
}

export function record(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown> : {}
}

export function queryString(values?: Query) {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(values ?? {})) {
    if (value != null && value !== '') params.set(key, String(value))
  }
  return params.size ? '?' + params : ''
}

const item = (id: string) => encodeURIComponent(id)

export function createApi(token: string, onUnauthorized: () => void) {
  async function send<T>(path: string, signal?: AbortSignal, init: RequestInit = {}, mime?: string): Promise<T> {
    const timeout = AbortSignal.timeout(mime ? 35_000 : 15_000)
    try {
      const headers = new Headers(init.headers)
      if (token) headers.set('Authorization', 'Bearer ' + token)
      const response = await fetch('/api' + path, {
        ...init, headers, signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
        cache: 'no-store', credentials: 'same-origin',
      })
      if (!response.ok) {
        if (response.status === 401 || response.status === 403) onUnauthorized()
        throw failure(response.status, await response.json().catch(() => undefined))
      }
      if (mime) {
        const data = await response.blob()
        if (data.type.split(';')[0] !== mime || !data.size) throw new ApiError(422, 'artifact_invalid')
        return data as T
      }
      return await response.json() as T
    } catch (error) {
      if (error instanceof ApiError || signal?.aborted) throw error
      throw new ApiError(0, timeout.aborted ? 'timeout' : 'offline')
    }
  }

  const update = <T>(path: string, method: string, body: unknown) =>
    send<T>(path, undefined, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

  return {
    dashboard: (signal?: AbortSignal) => send<Schemas['Dashboard']>('/dashboard', signal),
    system: (signal?: AbortSignal) => send<Schemas['SystemView']>('/system', signal),
    live: (signal?: AbortSignal) => send<{status: string}>('/health/live', signal),
    ready: (signal?: AbortSignal) => send<{status: string, database: string}>('/health/ready', signal),
    description: (signal?: AbortSignal) => send<{info: {version: string}}>('/openapi.json', signal),
    documents: (filter?: DocumentFilters, signal?: AbortSignal) =>
      send<Schemas['DocumentList']>('/documents' + queryString(filter), signal),
    document: (id: string, signal?: AbortSignal) => send<DocumentDetails>('/documents/' + item(id), signal),
    documentSummary: (id: string, run?: string, signal?: AbortSignal) =>
      send<Schemas['DocumentSummary']>('/documents/' + item(id) + '/summary' + queryString({run_id:run}), signal),
    fleet: (filters: AnalyticsFilters, signal?: AbortSignal) =>
      send<Overview>('/analytics/overview' + queryString(filters), signal),
    vehicles: (filters: AnalyticsFilters, signal?: AbortSignal) =>
      send<Schemas['VehicleList']>('/analytics/vehicles' + queryString(filters), signal),
    analyticBills: (filters: AnalyticsFilters, offset: number, signal?: AbortSignal) =>
      send<Schemas['AnalyticsBillList']>('/analytics/waybills' + queryString({...filters,limit:20,offset}), signal),
    job: (id: string, signal?: AbortSignal) => send<Job>('/jobs/' + item(id), signal),
    pages: (id: string, run: string, signal?: AbortSignal) =>
      send<Page[]>('/documents/' + item(id) + '/pages' + queryString({run_id: run}), signal),
    waybills: (filter?: WaybillFilters, signal?: AbortSignal) =>
      send<Schemas['WaybillList']>('/waybills' + queryString(filter), signal),
    waybill: (id: string, signal?: AbortSignal) => send<Schemas['WaybillDetail']>('/waybills/' + item(id), signal),
    fields: (id: string, signal?: AbortSignal) => send<Schemas['FieldView']>('/waybills/' + item(id) + '/fields', signal),
    validation: (id: string, revision?: number, signal?: AbortSignal) =>
      send<Validation>('/waybills/' + item(id) + '/validation' + queryString({revision}), signal),
    history: (id: string, offset: number, signal?: AbortSignal) =>
      send<Schemas['HistoryView']>('/waybills/' + item(id) + '/history' + queryString({offset}), signal),
    file: (kind: 'image' | 'crop' | 'pdf', id: string, signal?: AbortSignal) => {
      const path = kind === 'image' ? '/pages/' + item(id) + '/image'
        : kind === 'crop' ? '/fields/' + item(id) + '/crop' : '/documents/' + item(id) + '/pdf'
      return send<Blob>(path, signal, {}, kind === 'pdf' ? 'application/pdf' : 'image/png')
    },
    reprocess: (id: string, key: string) => send<Schemas['JobResult']>('/documents/' + item(id) + '/reprocess',
      undefined, {method: 'POST', headers: {'Idempotency-Key': key}}),
    correct: (id: string, cls: number, body: CorrectionRequest) =>
      update<Validation>('/waybills/' + item(id) + '/fields/' + cls, 'PATCH', body),
    review: (id: string, action: 'confirm' | 'validate' | 'reopen', body: ReviewRequest) =>
      update<Validation>('/waybills/' + item(id) + '/' + action, 'POST', body),
    upload(file: File, key: string, signal: AbortSignal, progress: (percent: number) => void) {
      return new Promise<UploadResult>((resolve, reject) => {
        if (signal.aborted) { reject(signal.reason); return }
        const xhr = new XMLHttpRequest()
        xhr.open('POST', '/api/documents')
        xhr.timeout = 120_000
        xhr.responseType = 'json'
        xhr.setRequestHeader('Authorization', 'Bearer ' + token)
        xhr.setRequestHeader('Idempotency-Key', key)
        const abort = () => xhr.abort()
        signal.addEventListener('abort', abort, {once: true})
        xhr.onloadend = () => signal.removeEventListener('abort', abort)
        xhr.upload.onprogress = (event) => {
          if (event.lengthComputable) progress(Math.round(100 * event.loaded / event.total))
        }
        xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'))
        xhr.onerror = () => reject(new ApiError(0, 'offline'))
        xhr.ontimeout = () => reject(new ApiError(0, 'timeout'))
        xhr.onload = () => {
          if (xhr.status === 401 || xhr.status === 403) onUnauthorized()
          const response: unknown = xhr.response
          const payload = record(response)
          if (xhr.status === 202 && typeof payload.document_job_id === 'string') resolve(payload as UploadResult)
          else reject(failure(xhr.status, response))
        }
        const form = new FormData()
        form.append('file', file, file.name)
        xhr.send(form)
      })
    },
  }
}
export type Api = ReturnType<typeof createApi>
