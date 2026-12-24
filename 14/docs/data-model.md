# Целевая модель данных

```mermaid
erDiagram
    source_documents ||--o{ document_jobs : processes
    source_documents ||--o{ document_pages : contains
    document_jobs ||--o{ waybills : produces
    waybills ||--o{ waybill_pages : groups
    document_pages ||--o{ waybill_pages : supplies
    document_pages ||--o{ extracted_fields : locates
    waybills ||--o{ extracted_fields : contains
    waybills ||--o{ validation_issues : receives
    extracted_fields ||--o{ field_corrections : changes
```

| Сущность | Назначение |
|---|---|
| `document_jobs` | Существующая таблица задач с UUID, статусом, попытками, ошибкой и JSONB результата |
| `source_documents` | PDF, локальный путь, SHA-256, размер и количество страниц |
| `document_pages` | Физические страницы с номером от 1, ролью, изображениями и преобразованиями |
| `waybills` | Самостоятельные путевые листы с результатом и статусом проверки |
| `waybill_pages` | Связь путевого листа со страницей, роль, порядок и уверенность группировки |
| `extracted_fields` | Класс поля, исходное и нормализованное значения, номер и ID страницы, bbox, detection confidence, OCR confidence и версии моделей |
| `validation_issues` | Код, уровень, контекст, версия правил и статус проверки |
| `field_corrections` | Неизменяемая история прежнего и нового значений, времени и автора исправления |

Один исходный PDF может включать несколько путевых листов. Геометрия в БД относится к оригинальному рендеру указанной страницы. Исправление проверяющего хранится отдельным событием и сохраняет исходное извлечение. Схема описывает будущие миграции. На этапе 3 применяется только существующая миграция `document_jobs`.
