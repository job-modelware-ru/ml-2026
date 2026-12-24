# Архитектура

| Сервис | Назначение | Сеть и хранилища |
|---|---|---|
| Nginx | Статическая страница и прокси `/api/` | Сеть `edge` для входящего трафика и внутренняя сеть `backend`. Порт опубликован на loopback |
| FastAPI | Health endpoints и миграции при старте | `backend`, том `documents` с правом записи |
| PostgreSQL | Таблица заданий и результатов | `backend`, постоянный том `postgres` |
| Worker | Жизненный цикл отдельного процесса, проверка наличия весов и диагностика | `backend`, одна GPU, `documents` и `models` в режиме чтения |
| Trainer | Диагностика ML-образа при запуске профиля `training` | `backend`, одна GPU, `data/datasets` в режиме чтения и том `models` с записью |
| Dataset Preparer | Пакетная подготовка изображения из PDF через профиль `data` | Общий ML-образ, без сети, GPU и зависимости от базы. `data/raw` доступен для чтения, `data/processed` для записи |
| Label Studio и локальный прокси | Ручная разметка через профиль `annotation` | Порт 8081 опубликован прокси на loopback. У Label Studio внутренняя сеть, том для SQLite и отдельные каталоги PNG в режиме чтения |

Браузер загружает страницу и опрашивает FastAPI через Nginx. Liveness отвечает при работающем процессе. Readiness выполняет `SELECT 1` и возвращает HTTP 503 при ошибке соединения или запроса. Nginx имеет собственный endpoint `/healthz`. PostgreSQL проверяет доступность через `pg_isready`. Compose запускает API после готовности PostgreSQL, а воркер проверяет жизнеспособность процесса независимо от наличия модели.

API, worker и Nginx работают от непривилегированных пользователей. API и worker используют одинаковый UID для общего тома. PostgreSQL использует штатный entrypoint образа, который запускает сервер от пользователя PostgreSQL. Compose использует init для Python-сервисов. Воркер обрабатывает SIGTERM и освобождает файл статуса.

Worker и Trainer используют один и тот же ML-образ и общий путь к модели. При отсутствии весов Worker остаётся `healthy`, а диагностика показывает `weights_missing`. Проверка Trainer подтвердила доступ к GPU, чтение датасета и возможность записи в том моделей. Контейнер Trainer завершает работу после диагностики.

## Схема задания

`document_jobs` хранит UUID, путь к PDF, статус, даты в UTC-совместимом типе `timestamptz`, число попыток, сведения об ошибке и результат в JSONB. Статусы задаются enum PostgreSQL. Индекс по статусу и времени создания предусмотрен для выборки очереди. SQLAlchemy обновляет `updated_at` при записи через ORM. На этапе 2 создана схема, фоновой выборки заданий пока нет.

## Целевые компоненты

```mermaid
flowchart LR
    Browser[Браузер] --> Nginx
    Nginx --> API[FastAPI]
    API --> DB[(PostgreSQL)]
    API --> PDF[(Локальные PDF)]
    PDF --> Worker
    Worker --> DB
    PDF --> Dataset[Dataset Tools]
    Dataset --> Label[Label Studio]
    Label --> Trainer
    Trainer --> Weights[(Веса)]
    Weights --> Worker
```

Четыре постоянных сервиса сохраняются. Trainer, [Dataset Preparer](data-preparation.md) и [Label Studio](annotation-guidelines.md) запускаются по требованию. После реализации загрузки API создаст задание, а Worker выполнит [конвейер ML](ml-pipeline.md). [Целевая модель данных](data-model.md) отделяет исходный PDF, физические страницы и отдельные путевые листы. [Правила проверки](validation-rules.md) применяются после нормализации, неоднозначности передаются оператору. Условия публикации приложения сверяются с лицензиями PyMuPDF и Ultralytics.
