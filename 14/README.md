# Waybill Analyzer

**v0.2.0, этап 13.** Основной сценарий — загрузить PDF, дождаться обработки и открыть автоматическую сводку. Подтверждение полей для её получения не требуется. Известные и частичные итоги обозначаются вместе с полнотой и происхождением. [Сводка](docs/document-summary-engine.md) · [Разделы интерфейса](docs/user-interface.md)

Для показа приложения подготовлен отдельный локальный стенд с вымышленными контрольными данными и фактическим результатом обработки тестового скана. [Демонстрация](docs/demo-guide.md)

**Релиз `v0.1.0-mvp`.** Первоначальные 12 этапов завершены в части экспериментального MVP. Техническая приёмка пройдена. Приёмка качества автоматического извлечения данных не пройдена. Фактический Resolver предложил 1 верное значение из 10 на одном независимом PDF. Ручная проверка обязательна, промышленная эксплуатация не утверждена. Приёмка реальным оператором и оценка экономии времени остаются открытыми. [История релиза](CHANGELOG.md) · [Манифест](docs/release-manifest.json) · [Приёмка](docs/acceptance-report.md)

Войдите локальным токеном оператора, чтобы загрузить PDF, дождаться обработки и проверить путевой лист. [Приложение](http://127.0.0.1:8080/) · [Запуск](docs/deployment-guide.md) · [Руководство оператора](docs/user-guide.md)

Waybill Analyzer — локальная система анализа сканов путевых листов Dimond Motors и выявления расхождений в данных. В релизе используются десять канонических классов, датасет `waybill-v1`, REST API `0.10.0`, ревизия PostgreSQL `0003_stage10_integrity` и правила `validation-v1`. [Канонические классы](app/ml/classes.v1.json) · [Конвейер ML](docs/ml-pipeline.md) · [Roadmap v0.2.0](docs/roadmap.md)

## Архитектура

Этап 8 завершён в части экспериментального MVP. Локальная команда Worker `recognize-pdf` подключает утверждённый Kansallisarkisto HTR. Результаты требуют ручной проверки. [Распознавание](docs/text-recognition.md) · [Заполненность](docs/field-occupancy.md) · [Независимая оценка](docs/final-evaluation.md)

Этап 9 завершён в части экспериментального MVP. Локальные команды `validate-pdf` и `validate-recognition` применяют утверждённые правила и сохраняют все альтернативы. Повторная проверка учитывает явные исправления оператора. [Нормализация](docs/normalization-engine.md) · [Движок проверки](docs/validation-engine.md) · [Ручная проверка](docs/manual-review-contract.md)

Backend этапа 10 и интерфейс этапа 11 согласованы в части экспериментального MVP. Swagger доступен по `http://127.0.0.1:8080/api/docs`. Для рабочих маршрутов нужен локальный bearer-токен из игнорируемого файла `data/private/operator-token`. Укажите свой путь через `WAYBILL_OPERATOR_TOKEN_PATH` при необходимости. При новой установке создайте файл с криптографически случайным токеном из 32 байт и ограничьте к нему доступ. [REST API](docs/rest-api.md) · [Развёртывание](docs/deployment-guide.md) · [Резервное копирование](docs/backup-and-restore.md)

- **Nginx** отдаёт интерфейс и проксирует `/api/`. Это единственный опубликованный порт, по умолчанию `127.0.0.1:8080`.
- **FastAPI** проверяет готовность PostgreSQL. При запуске API применяет миграции Alembic.
- **PostgreSQL** хранит задания в постоянном томе. У задания есть UUID, статус, путь к PDF, даты, число попыток, сведения об ошибке и результат JSONB.
- **Worker** использует отдельный ML-образ и резервирует одну NVIDIA GPU. Базовый процесс готов без весов. **Trainer** использует тот же образ и профиль `training`. Сейчас он выполняет диагностику при явном запуске.
- **Dataset Preparer** использует тот же ML-образ через профиль `data`. Читает локальные PDF и сохраняет PNG и метаданные.

Общий том предназначен для PDF. Тома PostgreSQL и весов отдельные. Датасет trainer монтируется с хоста в режиме чтения. Подробности в [описании архитектуры](docs/architecture.md).

## Окружение

- Docker Desktop с Linux-контейнерами и WSL2 Ubuntu 24.04 либо совместимый Linux Docker Engine с NVIDIA Container Toolkit.
- NVIDIA-драйвер с поддержкой CUDA для WSL2. Worker и Trainer проверены на RTX 3060 Laptop GPU с 6 ГиБ VRAM.
- Docker Compose с поддержкой GPU reservations. Python и Python-зависимости устанавливаются внутри образов.

## Запуск

В PowerShell из корня проекта создайте локальную конфигурацию и токен. Команды сохраняют уже созданные файлы.

```powershell
if (-not (Test-Path .env)) {
    $password = [Guid]::NewGuid().ToString('N') + [Guid]::NewGuid().ToString('N')
    (Get-Content -Raw .env.example).Replace('POSTGRES_PASSWORD=', "POSTGRES_PASSWORD=$password") |
        Set-Content -Encoding ascii .env
}
$tokenPath = 'data/private/operator-token'
if (-not (Test-Path -LiteralPath $tokenPath)) {
    New-Item -ItemType Directory -Force data/private | Out-Null
    $bytes = New-Object byte[] 32
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    ([Convert]::ToBase64String($bytes)) | Set-Content -LiteralPath $tokenPath -Encoding ascii -NoNewline
}
docker compose config --quiet
docker compose build api
docker compose build nginx
docker compose up -d --wait --wait-timeout 120 --no-build db api nginx
```

Откройте `http://127.0.0.1:8080/` и войдите токеном из `data/private/operator-token`. Этот запуск поднимает интерфейс, API и базу без GPU. Для распознавания PDF подключите проверенные пакеты моделей и запустите Worker. Репозиторий содержит исходный код и тесты. Обученные веса и рабочие данные поставляются отдельно. [Сборка Worker и подключение моделей](docs/deployment-guide.md)

Сборка по одному сервису обходит ошибку Windows Buildx с кириллицей в пути. Если изменили `WAYBILL_PORT`, используйте выбранный порт в URL и передайте его интеграционному тесту.

Для ML-сборки требуется свободное место именно на физическом диске, где лежат данные Docker Desktop. Установка CUDA-колёс, распаковка и экспорт образа используют место одновременно. Если сборка прервалась на экспорте из-за нехватки места, после освобождения диска повторите `docker compose build worker` с включённым кэшем.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/api/health/live
Invoke-RestMethod http://127.0.0.1:8080/api/health/ready
docker compose exec -T worker python -m pip check
docker compose exec -T worker python -m app.worker diagnose
docker compose --profile training run --rm --no-deps trainer
```

Диагностика проверяет импорт библиотек, единственный дистрибутив OpenCV, GPU и VRAM, тензорную операцию и NMS на CUDA, прямой проход архитектуры YOLOv8n на нулевом тензоре и рендер синтетического PDF. Она показывает пиковые выделение и резервирование памяти в аллокаторе PyTorch. Статус `weights_missing` означает, что Worker готов как сервис, а модель для инференса ещё недоступна. При ошибке проверки команда возвращает ненулевой код.

В проверенном запуске Worker использовал CUDA 12.6. Тестовый проход YOLOv8n выполнился на `cuda:0` с архитектурой из YAML и без загрузки обученных весов. Пик PyTorch составил 21,68 МиБ выделенной и 34 МиБ зарезервированной памяти. Внешний замер `nvidia-smi` с интервалом 100 мс показал 171 МиБ по устройству. Эти измерения относятся к диагностической нагрузке.

## Подготовка PDF

Локальные PDF размещаются в `data/raw`. Оригинальные RGB PNG и результаты записываются в `data/processed`.

```powershell
docker compose --profile data run --rm --no-deps dataset-preparer --dry-run
docker compose --profile data run --rm --no-deps dataset-preparer
docker compose --profile data run --rm --no-deps --entrypoint python dataset-preparer -m training.scripts.inspect_dataset
```

Формат результатов, настройка обрезки, лимиты и команды тестирования описаны в [руководстве по подготовке данных](docs/data-preparation.md).

## Разметка

Label Studio запускается через профиль `annotation` и открывается на `http://127.0.0.1:8081`. Проект Field Annotation использует оригинальные страницы из манифеста. Финальный локальный экспорт охватывает 34 страницы и 170 областей. Штатный валидатор зафиксировал 0 ошибок и одну сохранённую пометку на ревью. [Итоги этапа 4](docs/annotation-review-stage-4-2.md#завершение-этапа-4) · [Руководство по разметке](docs/annotation-guidelines.md) · [Решение по обрезке](docs/cropping-experiment.md)

## Обучающий датасет

Реальный пакет `data/datasets/waybill-v1/` содержит 34 страницы из семи PDF. Фиксированное разделение даёт 30 страниц для train и по две для validation и test. Обе будущие конфигурации YOLOv8n используют этот пакет. E1 отключает обучающие аугментации, E2 задаёт небольшие геометрические изменения и вариацию яркости во время обучения. Синтетический пилот отмечен как `rejected` и хранится для истории. Метрики на двух страницах каждого контрольного набора будут предварительными. [Формат и конфигурации](docs/dataset-design.md) · [Разделение](docs/dataset-splitting.md) · [Решение по синтетике](docs/synthetic-data.md)

## Классификация страниц и группировка

Worker поддерживает локальную команду `classify-pdf`. Версия `hog-gray-pooled-c0.1-v1` определяет `front`, `back` или `unknown`. WaybillGrouper предлагает группы внутри одного PDF. Результаты предварительной оценки составили 30/30 на групповой кросс-валидации train и 2/2 на validation. Предложены 16 полных пар, сохранены 32 страницы. Test зарезервирован для итоговой оценки. [Обучение, восстановление и запуск](docs/page-classification.md) · [Правила группировки](docs/waybill-grouping.md)

## YOLOv8 Detection

Этап 7 интегрировал утверждённую экспериментальную модель E2 в локальную команду Worker `detect-pdf`. Она сохраняет основные детекции, кандидатов, кропы и предупреждения. На validation recall при основном пороге составил 40%, все результаты требуют ручной проверки. Независимая проверка качества остаётся открытой. [Детектор](docs/field-detection.md) · [Кропы](docs/field-cropping.md) · [E1, E2 и E3](docs/yolo-training.md)

## Миграции и тесты

```powershell
docker compose exec -T api alembic upgrade head
docker compose exec -T api alembic current
docker compose exec -T api alembic check

docker build --target tests -f deploy/api/Dockerfile -t waybill-analyzer-tests:stage2 .
docker run --rm --network none waybill-analyzer-tests:stage2
powershell -NoProfile -ExecutionPolicy Bypass -File tests/integration/smoke.ps1
```

Интеграционный тест проверяет HTML, CSS, JS, ответы обоих health endpoints через Nginx и работу схемы PostgreSQL. Тестовая запись проверяется в транзакции с откатом. Для остановки сервисов используйте `docker compose stop`.

## Структура

| Путь | Содержимое |
|---|---|
| `app/api`, `app/db`, `app/config` | HTTP, модель задания, настройки PostgreSQL |
| `app/worker`, `app/ml`, `app/schemas` | Процесс воркера, диагностика, PDF-конвейер, классы YOLO и место для схем API |
| `migrations` | Миграции Alembic |
| `frontend`, `deploy`, `compose.yaml` | Интерфейс, Dockerfile, конфигурация Nginx и сервисы |
| `training`, `data`, `models` | Подготовка датасета, конфигурации и локальные артефакты |
| `tests`, `docs` | Тесты, архитектура и [план развития](docs/development-plan.md) |

Проверены Python 3.11.18, FastAPI 0.165.0, Uvicorn 0.55.0, SQLAlchemy 2.1.9, Alembic 1.20.1, Psycopg 3.3.9, PostgreSQL 17.12 и Nginx 1.30.8. ML-образ использует PyTorch 2.14.1+cu126, TorchVision 0.29.1+cu126, Ultralytics headless 8.4.173, EasyOCR 1.7.2, OpenCV headless 4.13.0.92, PyMuPDF 1.28.0 и NumPy 2.4.6.

Входные зависимости сборки находятся в `deploy/api/requirements.txt` и `deploy/worker/requirements.txt`. Полные списки фактически установленных пакетов получены командой `python -m pip freeze --all` из проверенных контейнеров. [API](docs/dependencies/api.txt) · [ML](docs/dependencies/ml.txt)

Текущий запуск рассчитан на локальную машину. Для внешнего доступа потребуется отдельно определить аутентификацию, TLS и правила хранения документов. Системные файлы и приватные данные держите вне исходников.
