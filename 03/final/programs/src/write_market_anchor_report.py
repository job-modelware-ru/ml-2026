"""Write the Russian research report for the market-as-baseline experiment."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiment import ROOT


RESULTS = ROOT / "results/market_anchor"


def decimal(value: float, digits: int = 4, signed: bool = False) -> str:
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:.{digits}f}".replace(".", ",")


def percent(value: float, digits: int = 2, signed: bool = False) -> str:
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value * 100:.{digits}f}%".replace(".", ",")


def weight_table(weights: pd.DataFrame) -> str:
    labels = {
        "baseline": "baseline",
        "xg": "xG",
        "context": "контекст",
        "full": "full",
    }
    rows = []
    for model in ["baseline", "xg", "context", "full"]:
        selected = weights[weights["base_model"] == model].set_index(
            "evaluation_season"
        )
        first = selected.loc["2023-2024"]
        second = selected.loc["2024-2025"]
        rows.append(
            "| {} | {} | {} | {} | {} |".format(
                labels[model],
                decimal(first.alpha, 2),
                decimal(second.alpha, 2),
                decimal(first.train_raw_model_minus_market, 5, signed=True),
                decimal(second.train_raw_model_minus_market, 5, signed=True),
            )
        )
    return "\n".join(rows)


def tuning_table(tuning: pd.DataFrame) -> str:
    selected = tuning[
        (tuning["base_model"] == "full")
        & (tuning["alpha"].isin([0.0, 0.01, 0.10, 0.25, 0.50, 1.0]))
    ].copy()
    pivot = selected.pivot(index="alpha", columns="evaluation_season", values="log_loss")
    baseline = pivot.loc[0.0]
    rows = []
    for alpha, row in pivot.iterrows():
        rows.append(
            "| {} | {} | {} | {} | {} |".format(
                decimal(alpha, 2),
                decimal(row["2023-2024"], 6),
                decimal(row["2023-2024"] - baseline["2023-2024"], 6, signed=True),
                decimal(row["2024-2025"], 6),
                decimal(row["2024-2025"] - baseline["2024-2025"], 6, signed=True),
            )
        )
    return "\n".join(rows)


def benchmark_table(metrics: pd.DataFrame) -> str:
    labels = {
        "early_market": "Ранний рынок",
        "market_plus_full": "Рынок + full",
        "raw_full": "Исходный full",
        "closing_market": "Closing market",
    }
    overall = metrics[metrics["scope"] == "overall"].set_index("system")
    rows = []
    for system in labels:
        row = overall.loc[system]
        rows.append(
            "| {} | {} | {} | {} | {} |".format(
                labels[system],
                int(row.n_matches),
                percent(row.accuracy),
                decimal(row.log_loss, 6),
                decimal(row.brier, 6),
            )
        )
    return "\n".join(rows)


def raw_full_strata(comparisons: pd.DataFrame) -> str:
    selected = comparisons[
        (comparisons["candidate"] == "raw_full")
        & (comparisons["benchmark"] == "early_market")
        & (comparisons["scope"].isin(["season", "league"]))
    ].copy()
    labels = {
        "2023-2024": "Сезон 2023/24",
        "2024-2025": "Сезон 2024/25",
        "bundesliga": "Bundesliga",
        "epl": "EPL",
        "laliga": "LaLiga",
    }
    rows = []
    order = ["2023-2024", "2024-2025", "bundesliga", "epl", "laliga"]
    for value in order:
        row = selected[selected["value"] == value].iloc[0]
        rows.append(
            "| {} | {} | {} | [{}, {}] |".format(
                labels[value],
                int(row.n_matches),
                decimal(row.delta_log_loss, 5, signed=True),
                decimal(row.ci95_low, 5, signed=True),
                decimal(row.ci95_high, 5, signed=True),
            )
        )
    return "\n".join(rows)


def case_table(casebook: pd.DataFrame, case_type: str) -> str:
    selected = casebook[casebook["case_type"] == case_type].head(5)
    rows = []
    for row in selected.itertuples():
        score = f"{int(row.source_home_goals)}:{int(row.source_away_goals)}"
        rows.append(
            "| {} | {} — {} | {} | {} | {} | {} |".format(
                str(row.date)[:10],
                row.home,
                row.away,
                score,
                row.target,
                percent(row.market_true_probability),
                percent(row.model_true_probability),
            )
        )
    return "\n".join(rows)


def main(output: Path = ROOT / "reports/market_as_baseline.md") -> None:
    weights = pd.read_csv(RESULTS / "weights.csv")
    tuning = pd.read_csv(RESULTS / "tuning.csv")
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    comparisons = pd.read_csv(RESULTS / "comparisons.csv")
    strategies = pd.read_csv(RESULTS / "strategy_metrics.csv")
    casebook = pd.read_csv(RESULTS / "casebook.csv")

    primary = comparisons[comparisons["primary"]].iloc[0]
    raw_full = comparisons[
        (comparisons["scope"] == "overall")
        & (comparisons["candidate"] == "raw_full")
        & (comparisons["benchmark"] == "early_market")
    ].iloc[0]
    overall = metrics[metrics["scope"] == "overall"].set_index("system")
    market = overall.loc["early_market"]
    closing = overall.loc["closing_market"]
    full = overall.loc["raw_full"]
    hybrid_strategy = strategies.set_index("strategy").loc[
        "market_plus_full_value_5pct"
    ]

    report = f"""# Рынок как бейзлайн: имеет ли модель добавочную информацию

Дата анализа: 25 октября 2026 года.<br>
Протокол v1.6 зафиксирован отдельным коммитом до расчёта результата.<br>
Основная оценка: 2 132 матча сезонов 2023/24 и 2024/25.

## Результат одним предложением

На обоих временных шагах прошлые сезоны присвоили всем четырём моделям вес **`alpha = 0`**: оптимальный рыночно-якорный прогноз оказался на 100% ранним рынком и на 0% моделью. Поэтому `full` не продемонстрировал информации, которую стоило бы добавлять к доступной до матча рыночной вероятности.

Это не утверждение, что футбол полностью предсказуем рынком или что полезной модели не может существовать. Результат уже: **данная система признаков и моделей не улучшает сильный доступный бейзлайн на этих временных проверках**.

## 1. Что изменилось в постановке задачи

Предыдущие этапы сравнивали модель и рынок как две независимые оценки. Здесь рынок стал исходной вероятностью, а модель получила право только корректировать её:

```text
r_k(alpha) = q_k^(1-alpha) × p_k^alpha / Z,
```

где `q` — нормализованная ранняя линия Bet365, `p` — вероятность модели, а `alpha` — доля модельной информации. При `alpha = 0` остаётся рынок, при `alpha = 1` — исходная модель.

Вес выбирался по log loss только на прошлом:

1. 2022/23 → применение к 2023/24;
2. 2022/23–2023/24 → применение к 2024/25.

Для каждого шага перебиралась заранее заданная сетка `0,00…1,00` с шагом `0,01`. При равенстве выбирался меньший вес. Один вес использовался сразу для трёх лиг; лиговых настроек и подбора по будущему результату не было.

## 2. Какие веса разрешило прошлое

| Компонент модели | alpha для 2023/24 | alpha для 2024/25 | Модель − рынок на прошлом 2022/23 | Модель − рынок на прошлом 2022/23–2023/24 |
|---|---:|---:|---:|---:|
{weight_table(weights)}

Все восемь решений находятся на границе `alpha = 0`. Причина одинакова: чистая модель имеет на прошлом больший log loss, чем ранний рынок. Для `full` проигрыш составляет {decimal(weights[(weights['base_model'] == 'full') & (weights['evaluation_season'] == '2023-2024')]['train_raw_model_minus_market'].iloc[0], 5, signed=True)} на первом шаге и {decimal(weights[(weights['base_model'] == 'full') & (weights['evaluation_season'] == '2024-2025')]['train_raw_model_minus_market'].iloc[0], 5, signed=True)} на втором.

Даже очень маленькая коррекция не помогла:

| alpha full | Log loss прошлого для прогноза 2023/24 | Δ к рынку | Log loss прошлого для прогноза 2024/25 | Δ к рынку |
|---:|---:|---:|---:|---:|
{tuning_table(tuning)}

При `alpha = 0,01` ухудшение мало, но уже направлено не в пользу модели. По мере роста веса цена отхода от рынка монотонно увеличивается.

![Выбранные веса](../results/market_anchor/weights.png)

## 3. Проверка на следующих сезонах

| Система | Матчей | Accuracy | Log loss ↓ | Brier ↓ |
|---|---:|---:|---:|---:|
{benchmark_table(metrics)}

Ранний рынок получил accuracy {percent(market.accuracy)} и log loss {decimal(market.log_loss, 6)}. Исходный `full` хуже по обоим показателям: {percent(full.accuracy)} и {decimal(full.log_loss, 6)}. Closing market остаётся немного сильнее раннего — log loss {decimal(closing.log_loss, 6)} — но это поздняя информация и потому не использовалось как честный бейзлайн момента решения.

Для заранее выбранного `market + full` разница с ранним рынком равна ровно {decimal(primary.delta_log_loss, 6, signed=True)}, 95%-й недельный bootstrap [{decimal(primary.ci95_low, 6)}; {decimal(primary.ci95_high, 6)}]. Интервал вырожден в ноль не из-за необычной статистической уверенности, а потому что `alpha = 0` делает два прогноза построчно идентичными. Заранее записанный критерий улучшения не выполнен.

Контрфактический полный переход к `full` даёт Δ log loss {decimal(raw_full.delta_log_loss, 5, signed=True)}, 95% интервал [{decimal(raw_full.ci95_low, 5, signed=True)}; {decimal(raw_full.ci95_high, 5, signed=True)}]. Интервал целиком выше нуля: отвергнутая коррекция действительно ухудшила бы вероятности на будущих сезонах.

![Сравнение качества](../results/market_anchor/benchmark.png)

## 4. Устойчивость контрфактического проигрыша full

| Срез | Матчей | Δ log loss full − ранний рынок | 95% интервал |
|---|---:|---:|---:|
{raw_full_strata(comparisons)}

Точечный проигрыш присутствует в обоих сезонах и во всех трёх лигах. Это не доказывает универсальное превосходство рынка, но показывает, что общий результат не создан одной лигой или одним сезоном.

Калибровка даёт ту же картину: линия `рынок + full` точно накладывается на ранний рынок, потому что модельный вес равен нулю. Исходный `full` отличается, но это отличие не уменьшает общую вероятностную ошибку.

![Калибровка](../results/market_anchor/calibration.png)

## 5. Что произошло со ставками

К рыночно-якорному `full` без изменений применено прежнее правило ставки: максимальный `p × odds − 1` должен быть не меньше 5%. Получено **{int(hybrid_strategy.n_bets)} ставок из {int(hybrid_strategy.n_matches)} матчей**.

Это ожидаемая механика, а не пропуск данных. После удаления маржи рыночная вероятность, умноженная на исходный коэффициент, находится ниже единицы. Поскольку прошлое выбрало `alpha = 0`, гибрид не выдумывает положительный edge поверх самой цены. Следовательно, прибыль и ROI здесь не равны нулевой доходности стратегии: стратегия **не входила в рынок**, и ROI не определён.

![Ставочная диагностика](../results/market_anchor/betting_diagnostic.png)

## 6. Почему отдельные хорошие примеры не меняют вывод

Полная коррекция `alpha = 1` иногда помогала отдельным матчам. Наиболее заметные случаи:

| Дата | Матч | Счёт | Исход | Вероятность факта рынком | Вероятность факта full |
|---|---|---:|---:|---:|---:|
{case_table(casebook, 'counterfactual_full_helps')}

Но симметрично существуют случаи, где она резко вредила:

| Дата | Матч | Счёт | Исход | Вероятность факта рынком | Вероятность факта full |
|---|---|---:|---:|---:|---:|
{case_table(casebook, 'counterfactual_full_hurts')}

Например, `full` повысил вероятность ничьей Leverkusen — Holstein Kiel с {percent(casebook[(casebook['case_type'] == 'counterfactual_full_helps')].iloc[0].market_true_probability)} до {percent(casebook[(casebook['case_type'] == 'counterfactual_full_helps')].iloc[0].model_true_probability)}, и матч действительно завершился 2:2. Но для сенсационной победы Las Palmas над Barcelona рынок давал {percent(casebook[(casebook['case_type'] == 'counterfactual_full_hurts')].iloc[0].market_true_probability)}, а `full` снизил оценку фактического исхода до {percent(casebook[(casebook['case_type'] == 'counterfactual_full_hurts')].iloc[0].model_true_probability)}. Выбор яркого примера постфактум не отвечает на вопрос о качестве на дистанции; log loss агрегирует оба типа случаев.

## 7. Связь с предыдущими этапами

Этап завершает причинную цепочку, найденную в проекте:

```text
модель без рыночного якоря
→ систематическое расхождение вероятностей
→ максимизация шумного edge по трём исходам
→ множество длинных ставок
→ отрицательный ROI
```

Рынок как бейзлайн обрывает цепочку в первой точке. Если модель не доказала добавочную информацию на прошлом, она не получает права создавать расхождение и ставку. Поэтому ноль ставок — содержательный защитный результат: система предпочла отсутствие действия ложной уверенности.

## 8. Вывод и следующий исследовательский вопрос

Гипотеза о полезной добавке `full` к раннему рынку **не подтверждена**. Более сильная практическая формулировка результата:

> До появления новых доказательств рынок должен быть нулевой моделью проекта, а любой ML-компонент обязан прогнозировать только остаток сверх рынка и заслужить ненулевой вес на строго прошлом периоде.

Следующий логичный этап — не новый классификатор исхода, а **остаточная модель относительно рынка**: рыночные log-odds становятся offset, а признаки xG, отдыха, новичка и формы пытаются объяснить только систематические ошибки рынка. Такая модель должна обучаться заново в walk-forward режиме и сравниваться с `alpha = 0`; её окончательная оценка всё равно должна пройти на ещё не исследованном сезоне 2026/27.

## 9. Ограничения

- Анализ ретроспективный: эти исторические сезоны уже рассматривались в проекте.
- Временная схема не использует исход собственного оценочного сезона для веса, но не отменяет исследовательскую осведомлённость о наборе данных.
- Bootstrap условен на уже выбранных весах и не включает повторный подбор `alpha` внутри каждой реплики.
- Ранние коэффициенты Football-Data — регулярные снимки линии, а не гарантия реального исполнения ставки.
- Нулевой вес относится к этим моделям, признакам, лигам и периоду; это не теорема о невозможности обыграть рынок.

## 10. Воспроизводимость

- протокол: `docs/market_anchor_protocol.md`;
- расчёт: `src/market_anchor.py`;
- генерация отчёта: `src/write_market_anchor_report.py`;
- таблицы, графики и машинный паспорт: `results/market_anchor/`;
- автоматические проверки: `tests/test_market_anchor.py`.
"""
    output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
