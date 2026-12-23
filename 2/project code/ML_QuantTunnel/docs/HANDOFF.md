# Передача проекта: как запустить и продемонстрировать

Документ для человека, который получает проект впервые. Всё необходимое
лежит в репозитории, включая обученные модели, — дообучать ничего не нужно.

## Что вы получаете

- **Веб-приложение** «симулятор квантового туннелирования»: FastAPI-бэкенд
  (инференс) + Streamlit-фронтенд (панель, анимация, верификация).
- **6 обученных моделей** в `ML_QuantTunnel/checkpoints/`:
  - per-config (фиксированные конфигурации, тесты 1–4):
    `pinn_free-51.pt`, `pinn_barrier_sup2-0.pt`, `pinn_barrier_above-0.pt`,
    `pinn_well-0.pt`;
  - параметрические (произвольные параметры без переобучения):
    `pinn_param_barrier.pt` (W, d, ε, b), `pinn_param_well.pt` (U₀, a, ε, b).
- **Доказательную базу**: отчёты валидации (`checkpoints/*_report.md`,
  `test5_report.md`, `reference_report.md`), фигуры и GIF
  (`checkpoints/figures/`), презентацию (`docs/presentation.html`).

Точность (валидация на свежих конфигурациях): per-config тесты 1–5 пройдены
по обоим критериям; параметрические модели — 100% конфигураций проходят
критерий по D (барьер mean 0.020 при пороге 0.05; яма mean 0.015 при пороге
0.10), норма после ренормировки на инференсе ~10⁻⁸.

## Требования

- Python 3.10–3.12 (проверено на 3.12).
- ~1.5 ГБ диска под репозиторий + venv. GPU **не нужен** (всё считалось на CPU).
- Проверенные версии (работает и на соседних): torch 2.8 (CPU), deepxde 1.15,
  streamlit 1.67, fastapi 0.163, uvicorn 0.32, plotly 6.3, numpy 2.x,
  scipy 1.16, matplotlib 3.8.

## Установка (5 минут)

```bash
git clone https://github.com/AnastasiaHudina/QuantTunnel
cd QuantTunnel
python -m venv venv
# Windows: venv\Scripts\activate | Linux/macOS: source venv/bin/activate
pip install -r ML_QuantTunnel/requirements.txt
```

Если нужен лёгкий CPU-only torch (Linux тянет CUDA-колёса по умолчанию):
`pip install torch --index-url https://download.pytorch.org/whl/cpu`
перед установкой остальных пакетов.

## Запуск

**Вариант А — одной командой:**

- Windows: `run_app.bat` (из корня репозитория);
- Linux/macOS: `bash run_app.sh`.

Скрипт поднимает бэкенд, дожидается его готовности, поднимает фронтенд и
открывает браузер. Остановка: закрыть окна серверов / Ctrl+C.

**Вариант Б — вручную (два терминала из `ML_QuantTunnel`):**

```bash
set DDE_BACKEND=pytorch        # Windows; на Linux: export DDE_BACKEND=pytorch
python -m uvicorn webapp.backend:app --host 127.0.0.1 --port 8000
python -m streamlit run webapp/frontend.py        # второй терминал
```

Открыть http://localhost:8501. Первый запрос грузит модели ~30–60 с —
это нормально, дальше всё мгновенно.

## Проверка, что всё работает

1. `http://127.0.0.1:8000/api/health` → `{"status":"ok", ...}`.
2. В приложении: Готовые сценарии → Барьер → «туннелирование (ε<W)» →
   инфопанель: D_PINN ≈ 0.349, D_ref ≈ 0.377, |ΔD| ≈ 0.028 (OK),
   норма ≈ 5·10⁻⁴ (OK).
3. Параметрический PINN → Яма → ползунок ε через 1.19: D скачет к ~1
   (резонанс), график резонансов ниже показывает пики.

## Демонстрация

Готовый сценарий показа на 5 минут и ответы на вероятные вопросы комиссии:
`ML_QuantTunnel/docs/demo_onepage.md`.

**Резервный вариант без запуска приложения** (если на площадке нет Python
или что-то пошло не так): открыть `ML_QuantTunnel/docs/presentation.html`
в браузере — самодостаточные слайды со встроенными фигурами и GIF-анимациями
(`checkpoints/figures/demo_*.gif` дублируются отдельно).

## Если что-то не так

| Симптом | Причина / лечение |
|---|---|
| Порт 8000/8501 занят | Убить процесс или сменить порт: `--port 8001` у uvicorn и переменная `QUANTTUNNEL_API=http://127.0.0.1:8001` у streamlit |
| `No module named 'deepxde'` и т.п. | Не активирован venv или не выполнен `pip install -r requirements.txt` |
| Страница Streamlit пустая | Бэкенд ещё не поднялся: дождаться `/api/health`; логи — `webapp/backend.log`, `webapp/frontend.log` |
| Кракозябры в консоли Windows | `set PYTHONUTF8=1` (launcher уже делает) |
| Мало места на C: | Приложение пишет только в папку репозитория; clone/venv можно ставить на любой диск |

## Структура и переобучение (если понадобится)

- `ML_QuantTunnel/webapp/` — приложение; `model/`, `physics/` — модели и физика;
  `scripts/0..13_*` — проверки, обучения, фигуры (нумерация = порядок).
- Датасеты для параметрических моделей не лежат в репозитории (тяжёлые),
  воспроизводятся: `python configs/make_dataset.py --potential barrier|well`.
- Полный цикл обучения параметрической модели: `8_train_param.py` →
  `8b_norm_finetune_param.py` → `9_validate_param.py` (барьер),
  `10a/10b/10c/10d` (яма). Per-config: `1..4_train_*.py`, проверка `5_check_norm_all.py`.
- Метод и его обоснование (почему предобучение на эталоне, а не чистый
  PDE-лосс): `docs/validation_plan.md`, `README.md` корня, отчёты в
  `Отчеты/` у владельца проекта.

## Способы передачи

1. **Git-клон** (основной): репозиторий публичный, тег `v1.1` — состояние
   «готово к показу».
2. **Архив без истории**: `git archive --format=zip -o quanttunnel.zip v1.1`
   (~40 МБ, включает модели и фигуры).
3. **Hugging Face Spaces** (опционально): даёт публичную ссылку без установки
   у принимающей стороны; требует аккаунта — см. план в отчётах.