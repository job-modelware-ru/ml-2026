# Пояснение к структуре ML_QuantTunnel

Код проекта. Общее описание и физическая постановка — в корневом `README.md`.

## Структура
```
ML_QuantTunnel/
├── checkpoints/ веса обученных моделей и отчёты валидации
├── configs/     генератор физических конфигураций
├── docs/        документация и пояснения
├── model/       PINN-модели на DeepXDE
├── physics/     физический модуль + эталонный решатель
└── scripts/     обучение и проверки
```


## Что где лежит

**`physics/`** — чистые функции физики, без нейросетей:
- `constants.py` — система единиц (ℏ = 1, m = 1)
- `potentials.py` — потенциалы барьера и ямы
- `initial_condition.py` — гауссов пакет и его нормировка
- `boundary_conditions.py` — граничные условия ψ(±L) = 0
- `analytics.py` — формулы для коэффициента прохождения D:
  точечные (монохроматические) `D_barrier_below_W`, `D_barrier_above_W`,
  `D_well`, диспетчер `D_barrier` и усреднённые по спектру пакета
  `D_packet_barrier`, `D_packet_well`
- `reference_solver.py` — эталонный решатель TDSE (split-operator FFT,
  схема Странга). Даёт точное Ψ(x,t) и D_ref(t) для валидации и
  визуализации; верифицирован против точного гауссова решения (V=0).

**`docs/`** — документация:
- `validation_plan.md` — план тестов для валидации

**`configs/`** — генератор конфигураций:
- `generator.py` — генерация наборов (W, d, ε, b), разбиение train/val/test

**`model/`** — PINN на DeepXDE (бэкенд PyTorch, `DDE_BACKEND=pytorch`):
- `pinn_free.py` — Тест 1: свободное движение (V=0)
- `pinn_barrier.py` — Тест 2: туннелирование (ε < W)
- `pinn_barrier_above.py` — Тест 3: надбарьерное прохождение (ε > W)
- `pinn_well.py` — Тест 4: резонанс в яме

Во всех моделях `build_model(..., net_width, net_depth)` задаёт ёмкость
сети, `compile_model(..., ic_weight, bc_weight)` — веса IC/BC в функции
потерь (рекомендации Отчёта 9, Шаги 2-3).

**`scripts/`** — обучение и проверки (нумерация = порядок запуска):
- `0_check_physics.py` — единый скрипт проверки физического модуля
- `1_train_free_particle.py` — Тест 1: обучение/дообучение свободного PINN
- `2_train_barrier.py` — Тест 2: обучение + валидация против D_ref(T)
- `3_train_barrier_above.py` — Тест 3
- `4_train_well.py` — Тест 4
- `5_check_norm_all.py` — Тест 5: сохранение нормы во всех моделях
- `6_check_reference.py` — эталонные D_ref(t) для всех тестов
  (результат: `checkpoints/reference_report.md`)
- `7_visualize.py` — профили |Ψ|² и кривые D(t)/норма(t): PINN против эталона
- `train_utils.py` — общая машинерия обучения для скриптов 2-4

## Запуск проверки физики

```bash
python scripts/0_check_physics.py
```

## Презентация и материалы

- `docs/presentation.html` — итоговая презентация (11 слайдов, листание
  стрелками), figures и GIF встроены.
- `docs/presentation_outline.md` — текстовый скелет слайдов.
- `docs/demo_onepage.md` — one-page инструкция для живого демо.
- `checkpoints/figures/pres_*` — фигуры слайдов; `demo_*.gif` — резервные
  анимации.

## Обучение PINN (свободное движение)

```bash
# обучение с нуля
DDE_BACKEND=pytorch python scripts/1_train_free_particle.py

# дообучение из чекпоинта + доводка L-BFGS
DDE_BACKEND=pytorch python scripts/1_train_free_particle.py \
    --resume checkpoints/pinn_free-8000.pt --iterations 0 --lbfgs_maxiter 3000
```

## Обучение PINN (Тесты 2-4)

Рецепт по умолчанию — Шаг 1 из Отчёта 9 (02.11-08.11):
15000 Adam + 2000 L-BFGS + 500 L-BFGS со штрафом за норму.

```bash
# Тест 2, базовый рецепт
python scripts/2_train_barrier.py

# float64: L-BFGS в float32 упирается в точность и останавливается
# через ~100-200 итераций; float64 снимает ограничение (медленнее Adam)
python scripts/2_train_barrier.py --float64

# Шаг 2 (ёмкость сети), если Шаг 1 не помог
python scripts/2_train_barrier.py --width 100 --depth 6

# Шаг 3 (усиление IC), для Тестов 3-4 при провалах нормы
python scripts/3_train_barrier_above.py --ic_weight 100

# дообучение от весов старого чекпоинта (без состояния оптимизатора)
python scripts/2_train_barrier.py --init_weights checkpoints/pinn_barrier-6004.pt

# только оценка чекпоинта, без обучения
python scripts/2_train_barrier.py --eval_only checkpoints/pinn_barrier-6004.pt
```

Все опции: `python scripts/2_train_barrier.py --help`.

Рядом с финальным чекпоинтом сохраняется JSON-сайдкар с архитектурой
и рецептом — его читают `5_check_norm_all.py` и `7_visualize.py`.

## Валидация: почему цель — D_ref(T), а не точечная формула D(ε)

Начальное условие — гауссов пакет с широким спектром (σ_p = ħ/(√2·b)),
поэтому:

1. Асимптотическая (t→∞) вероятность прохождения — `D_packet`, усреднённый
   по спектру, а не точечный D(ε). Для Теста 3 разница заметна:
   D точечный = 0.809, D_packet = 0.723.
2. На конечном горизонте T прошедший пакет ещё не полностью ушёл за
   потенциал, и D(T) ниже асимптотики (Тест 2: D_ref(8) = 0.385 против
   D_packet = 0.429).

Эталонный решатель (`physics/reference_solver.py`) даёт точное D_ref(T)
с учётом обоих эффектов — именно с ним сравнивается D_PINN(T)
(критерии: |ΔD| < 0.05 для Тестов 2-3, < 0.10 для Теста 4;
норма: max|norm−1| < 1e-3 на всём горизонте).

```bash
# эталонные значения для всех тестов
python scripts/6_check_reference.py

# визуализация: профили |Ψ|² при t=0, T/2, T и кривые D(t), норма(t)
python scripts/7_visualize.py --test 2

# Тест 5: норма во всех обученных моделях
python scripts/5_check_norm_all.py
```