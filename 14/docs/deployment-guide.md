# Локальное развёртывание Waybill Analyzer

Текущая версия `v0.2.0` использует REST API `0.10.0`, схему PostgreSQL `0003_stage10_integrity` и правила `validation-v1`. Для уже обработанного PDF открывается автоматическая сводка. История предыдущего релиза и контрольные суммы модельных пакетов сохранены в манифесте. [Сводка](document-summary-engine.md) · [Манифест релиза](release-manifest.json)

Один PDF может содержать несколько листов. Классификатор определяет сторону, группировщик предлагает принадлежность страниц, YOLO выделяет поля, HTR читает текст, а правила проверяют согласованность.

Архитектура включает Nginx со статическим React-клиентом, FastAPI, PostgreSQL и GPU Worker. PostgreSQL хранит очередь, версии результатов и историю ревью. Двоичные файлы и веса находятся в отдельных Docker Volumes. Label Studio и прокси разметки доступны в отдельном профиле.

Штатная среда — Docker Desktop с Linux-контейнерами и WSL2, NVIDIA GPU и достаточным дисковым резервом. Для восстановленной установки используйте проверенные образы, согласованный снимок PostgreSQL и файлов, а также утверждённые веса с контрольными суммами. Создайте `.env` по образцу и заведите локальный файл токена по инструкции README. Доступ извне требует отдельного проектирования безопасности.

Для уже развёрнутого экземпляра с проверенными образами используйте:

```powershell
docker compose config --quiet
docker compose up -d --wait --wait-timeout 120 --no-build
docker compose ps
```

Для чистой установки создайте конфигурацию и токен, затем соберите и запустите API, Nginx и PostgreSQL по инструкциям README. Для распознавания восстановите в том `waybill-analyzer_models` проверенные пакеты классификатора, детектора и HTR. Используйте согласованную локальную копию и сверяйте контрольные суммы с манифестом. [Запуск из чистого клона](../README.md#запуск) · [Восстановление моделей](backup-and-restore.md)

```powershell
docker compose config --quiet
docker build -f deploy/worker/Dockerfile -t waybill-analyzer-ml:stage2 .
docker build -t waybill-analyzer-htr:research deploy/htr
docker compose build worker
docker compose up -d --wait --wait-timeout 120 --no-build
docker compose ps
powershell -NoProfile -ExecutionPolicy Bypass -File tests/integration/smoke.ps1
```

Запуск API применяет Alembic. Проверка готовности отвечает на `/api/health/ready`. После обновления сверяйте версию схемы и healthchecks всех активных сервисов. Label Studio запускается отдельно через профиль `annotation`. [Рабочий интерфейс](http://127.0.0.1:8080/) · [Swagger](http://127.0.0.1:8080/api/docs) · [Резервное копирование](backup-and-restore.md)
