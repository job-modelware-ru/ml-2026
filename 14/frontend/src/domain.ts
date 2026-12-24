import { record } from './api'
import type { Candidate } from './api'

export const fields = [
  ['doc_date', 'Дата путевого листа'], ['vehicle_model', 'Марка и модель'], ['vehicle_plate', 'Госномер'],
  ['odometer_start', 'Одометр при выезде'], ['odometer_end', 'Одометр при возвращении'],
  ['distance_km', 'Пробег, км'], ['departure_time', 'Время выезда'], ['return_time', 'Время возвращения'],
  ['working_hours', 'Время в наряде, мин'], ['driver_name', 'ФИО водителя'],
] as const
export const ruleNames: Record<string, string> = {
  V001: 'Порядок показаний одометра', V002: 'Соответствие пробега', V003: 'Время и переход через полночь',
  V004: 'Время в наряде', V005: 'Формат госномера', V006: 'Дата путевого листа', V007: 'Обязательные поля',
  V008: 'Качество распознавания', V009: 'Непрерывность одометра', V010: 'Возможный дубль',
  V011: 'Группировка страниц', V012: 'Пробег и скорость',
}
export const statuses: Record<string,string> = {
  pending: 'В очереди', processing: 'Обрабатывается', completed: 'Завершено', failed: 'Ошибка',
  draft: 'На проверке', confirmed: 'Подтверждён', confirmed_empty: 'Пустота подтверждена',
  unconfirmed: 'Без подтверждения', front: 'Лицевая', back: 'Оборотная', unknown: 'Не определено',
  passed: 'Пройдено', warning: 'Предупреждение', not_evaluated: 'Не проверено',
  complete: 'Полный комплект', incomplete: 'Неполный комплект', ambiguous: 'Неоднозначно',
  missing: 'Нет детекций', conflicting_values: 'Есть расхождения', multiple_candidates: 'Несколько кандидатов',
  unresolved: 'Требуется ввод', normalized: 'Нормализовано', likely_filled: 'Вероятно заполнено',
  likely_empty: 'Вероятно пусто', recognized: 'Распознано',
}
export const explanations: Record<string, string> = {
  possible_midnight_crossing: 'Время возвращения раньше времени выезда. Уточните день возвращения.',
  equal_times_ambiguous: 'Время выезда и возвращения совпадает. Уточните день возвращения.',
  insufficient_verified_history: 'Недостаточно подтверждённых данных о предыдущих поездках.',
  exact_pdf_sha256_duplicate: 'Те же байты PDF импортированы повторно.',
  rule_disabled: 'Правило отключено в конфигурации.',
}
export const labelField = (name: unknown) => fields.find(x => x[0] === name)?.[1] ?? display(name)
export const display = (value: unknown) => value === null || value === undefined || value === '' ? '—'
  : typeof value === 'object' ? JSON.stringify(value) : String(value)
export const localDate = (value?: string | null, withTime = true) => value
  ? new Intl.DateTimeFormat('ru-RU', withTime ? {dateStyle:'short', timeStyle:'short'} : {dateStyle:'short'})
    .format(new Date(value.length === 10 ? value + 'T12:00:00' : value)) : '—'
export const size = (n: number) => n >= 1048576 ? (n / 1048576).toFixed(1) + ' МиБ' : Math.ceil(n / 1024) + ' КиБ'
export function box(candidate: Candidate, width: number, height: number) {
  const raw = record(candidate.prediction.detection).bbox_xyxy
  if (!Array.isArray(raw) || raw.length !== 4 || raw.some(v => typeof v !== 'number' || !Number.isFinite(v))) return null
  const [x0, y0, x1, y1] = raw as number[]
  if (x0 < 0 || y0 < 0 || x1 > width || y1 > height || x1 <= x0 || y1 <= y0) return null
  return {x:x0, y:y0, width:x1-x0, height:y1-y0}
}
export const activeJob = (status?: string | null) => status === 'pending' || status === 'processing'
export function exactInput(cls: number, value: string): string | number {
  const text = value.trim()
  if ([3,4].includes(cls)) {
    if (!/^\d+$/.test(text) || !Number.isSafeInteger(Number(text))) throw new Error('Введите целое неотрицательное число.')
    return Number(text)
  }
  if ([5,8].includes(cls) && !/^\d{1,18}(\.\d{1,16})?$/.test(text)) throw new Error('Введите число с точкой в качестве разделителя.')
  if (!text) throw new Error('Введите значение или явно подтвердите пустоту.')
  return text
}
