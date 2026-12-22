"""Render the research report for the frozen false-edge anatomy stage."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiment import ROOT


RESULTS = ROOT / "results/false_edge_anatomy"
REPORT = ROOT / "reports/false_edge_anatomy.md"


def pct(value: float, digits: int = 2, signed: bool = False) -> str:
    number = value * 100
    prefix = "+" if signed and number > 0 else ""
    return f"{prefix}{number:.{digits}f}%".replace("-", "−").replace(".", ",")


def dec(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "−").replace(".", ",")


def integer(value: float | int) -> str:
    return f"{int(value):,}".replace(",", " ")


def score(row: pd.Series) -> str:
    return f"{int(row.source_home_goals)}:{int(row.source_away_goals)}"


def main() -> None:
    metrics = pd.read_csv(RESULTS / "anatomy_metrics.csv")
    policies = pd.read_csv(RESULTS / "counterfactual_policies.csv").set_index("model")
    components = pd.read_csv(RESULTS / "component_summary.csv").set_index("scope")
    casebook = pd.read_csv(RESULTS / "casebook.csv")
    overall = metrics[
        (metrics["universe"] == "primary") & (metrics["axis"] == "overall")
    ].iloc[0]
    bet_only = metrics[
        (metrics["universe"] == "bet_only") & (metrics["axis"] == "overall")
    ].iloc[0]
    origin = metrics[
        (metrics["universe"] == "primary") & (metrics["axis"] == "edge_origin")
    ].set_index("value")
    odds = metrics[
        (metrics["universe"] == "primary") & (metrics["axis"] == "odds_band")
    ].set_index("value")
    edge = metrics[
        (metrics["universe"] == "primary") & (metrics["axis"] == "edge_band")
    ].set_index("value")

    component_rows = []
    for key, label in [
        ("all", "Все основные ставки"),
        ("neither", "Ставка согласна с рынком"),
        ("bet_only", "Только ставка спорит с рынком"),
        ("both", "Решение и ставка спорят с рынком"),
    ]:
        row = components.loc[key]
        component_rows.append(
            "| "
            + " | ".join(
                [
                    label,
                    integer(row.n_bets),
                    pct(row.component_market_tax, signed=True),
                    pct(row.component_baseline_divergence, signed=True),
                    pct(row.component_xg, signed=True),
                    pct(row.component_context, signed=True),
                    pct(row.average_claimed_edge, signed=True),
                    pct(row.roi, signed=True),
                ]
            )
            + " |"
        )

    policy_rows = []
    for key, label in [
        ("baseline", "baseline"),
        ("xg", "baseline + xG"),
        ("context", "baseline + контекст"),
        ("full", "full"),
    ]:
        row = policies.loc[key]
        policy_rows.append(
            "| "
            + " | ".join(
                [
                    label,
                    integer(row.n_bets),
                    pct(row.average_claimed_edge, signed=True),
                    pct(row.hit_rate),
                    dec(row.average_odds),
                    pct(row.roi, signed=True),
                    f"[{pct(row.roi_ci95_low)}; {pct(row.roi_ci95_high)}]",
                    pct(row.market_conflict_share),
                ]
            )
            + " |"
        )

    origin_rows = []
    for key, label in [
        ("baseline_carried", "Уже выбрано baseline"),
        ("xg_only_path", "Путь только через xG"),
        ("context_only_path", "Путь только через контекст"),
        ("both_single_paths", "Оба однофакторных пути"),
        ("joint_or_switch", "Только совместно / смена выбора"),
    ]:
        row = origin.loc[key]
        origin_rows.append(
            "| "
            + " | ".join(
                [
                    label,
                    integer(row.n_bets),
                    pct(row.share_universe),
                    pct(row.average_claimed_edge, signed=True),
                    pct(row.average_selection_lift, signed=True),
                    pct(row.roi, signed=True),
                    f"[{pct(row.roi_ci95_low)}; {pct(row.roi_ci95_high)}]",
                ]
            )
            + " |"
        )

    odds_rows = []
    for key in ["<3", "3-4.99", "5-7.99", ">=8"]:
        row = odds.loc[key]
        odds_rows.append(
            "| "
            + " | ".join(
                [
                    key.replace("-", "–").replace(">=", "≥"),
                    integer(row.n_bets),
                    pct(row.full_probability),
                    pct(row.early_market_probability),
                    pct(row.observed_frequency),
                    pct(row.full_probability_gap, signed=True),
                    pct(row.roi, signed=True),
                ]
            )
            + " |"
        )

    edge_rows = []
    for key in ["5-9.99%", "10-24.99%", "25-49.99%", ">=50%"]:
        row = edge.loc[key]
        edge_rows.append(
            "| "
            + " | ".join(
                [
                    key.replace("-", "–").replace(">=", "≥").replace(".", ","),
                    integer(row.n_bets),
                    pct(row.average_claimed_edge, signed=True),
                    pct(row.roi, signed=True),
                    f"[{pct(row.roi_ci95_low)}; {pct(row.roi_ci95_high)}]",
                    pct(row.edge_optimism, signed=True),
                ]
            )
            + " |"
        )

    cases = casebook.groupby("case_type", sort=False).head(1).set_index("case_type")
    xg_case = cases.loc["largest_xg_contribution"]
    context_case = cases.loc["largest_context_contribution"]
    lift_case = cases.loc["largest_selection_lift"]
    win_case = cases.loc["highest_edge_win"]

    report = rf"""# Анатомия ложного edge

**Дата:** 25.10.2026.

**Статус:** ретроспективная диагностика по протоколу v1.5, зафиксированному до расчёта. Модели не переобучались, порог ставки 5% не менялся.

## Результат в одном абзаце

Основная политика заявила средний edge **{pct(overall.average_claimed_edge, signed=True)}**, но получила ROI **{pct(overall.roi, signed=True)}**. Разрыв между ожиданием и фактом равен {pct(overall.edge_optimism, signed=True)}, 95% недельный bootstrap [{pct(overall.edge_optimism_ci95_low)}; {pct(overall.edge_optimism_ci95_high)}]. Модель обещала выбранным исходам частоту {pct(overall.full_probability)}, хотя они реализовались в {pct(overall.observed_frequency)}; ранний рынок давал {pct(overall.early_market_probability)}. Точная декомпозиция показала: главный источник edge — уже существовавшее в `baseline` расхождение с рынком, а не xG или календарь.

![Декомпозиция edge](../results/false_edge_anatomy/edge_decomposition.png)

## 1. Точная декомпозиция

Для каждой ставки edge точно разложен на четыре части:

\[
edge_{{full}}=(odds\cdot q_{{market}}-1)
+odds(p_{{baseline}}-q_{{market}})
+odds\phi_{{xG}}
+odds\phi_{{context}}.
\]

| Группа | Ставок | Ценовая маржа | Baseline − рынок | xG | Контекст | Итоговый edge | ROI |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(component_rows)}

Во всех 2 208 ставках базовое расхождение с рынком даёт {pct(components.loc['all', 'component_baseline_divergence'], signed=True)} edge, xG — {pct(components.loc['all', 'component_xg'], signed=True)}, контекст — {pct(components.loc['all', 'component_context'], signed=True)}, а ценовая маржа отнимает {pct(abs(components.loc['all', 'component_market_tax']))}. Сумма точно равна {pct(components.loc['all', 'average_claimed_edge'], signed=True)}. Атрибуция xG и контекста выполнена двухфакторным Shapley-разложением и описывает выход модели, а не причинный эффект футбольного фактора.

## 2. Главное искажение создаёт выбор максимального edge

Во всех ставках выбор максимального `p × odds − 1` поднимает edge относительно edge наиболее вероятного исхода `full` в среднем на {pct(overall.average_selection_lift, signed=True)}. В `bet-only` ставках этот `selection_lift` равен **{pct(bet_only.average_selection_lift, signed=True)}**. Сам выбранный длинный исход имеет edge {pct(bet_only.average_claimed_edge, signed=True)}, тогда как исход с максимальной вероятностью `full` имел средний edge **{pct(bet_only.average_claimed_edge - bet_only.average_selection_lift, signed=True)}**. Именно переход к другому исходу превращает отрицательное ожидание в видимый edge.

В `bet-only` группе `full` обещает выбранному исходу {pct(bet_only.full_probability)}, рынок — {pct(bet_only.early_market_probability)}, а фактическая частота равна {pct(bet_only.observed_frequency)}. Рынок ошибается на {pct(bet_only.market_probability_gap, signed=True)}, модель — на {pct(bet_only.full_probability_gap, signed=True)}.

## 3. Проблема не сводится к xG или календарю

Одинаковое правило edge механически применено к четырём уже сохранённым моделям. Это контрфактическая диагностика, а не новые стратегии.

| Набор признаков | Ставок | Заявленный edge | Hit rate | Средний коэф. | ROI | 95% интервал | Спор с рынком |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(policy_rows)}

Все четыре варианта имеют отрицательный ROI и интервал ниже нуля. Удаление xG или контекста не исправляет механизм. Более того, 1 499 из 2 208 ставок ({pct(origin.loc['baseline_carried', 'share_universe'])}) уже выбирались `baseline` с тем же исходом и порогом.

| Путь к решению full | Ставок | Доля | Edge | Selection lift | ROI | 95% интервал |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(origin_rows)}

Положительный ROI малой группы `context_only_path` имеет широкий интервал, включающий ноль. Он не считается найденной стратегией.

![Пути решения](../results/false_edge_anatomy/decision_paths.png)

## 4. Калибровка ломается во всех диапазонах коэффициентов

| Ранний коэффициент | Ставок | Вероятность full | Вероятность рынка | Факт | Ошибка full | ROI |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(odds_rows)}

Даже при коэффициентах ниже 3 рыночная оценка {pct(odds.loc['<3', 'early_market_probability'])} почти совпадает с фактом {pct(odds.loc['<3', 'observed_frequency'])}, тогда как `full` даёт {pct(odds.loc['<3', 'full_probability'])}. Для коэффициентов от 8 рынок даёт {pct(odds.loc['>=8', 'early_market_probability'])} при факте {pct(odds.loc['>=8', 'observed_frequency'])}; `full` завышает шанс до {pct(odds.loc['>=8', 'full_probability'])}. Большой коэффициент умножает эту ошибку и создаёт большой видимый edge.

| Заявленный edge | Ставок | Средний edge | ROI | 95% интервал ROI | Разрыв edge − ROI |
|---|---:|---:|---:|---:|---:|
{chr(10).join(edge_rows)}

Рост заявленного edge не превращается в рост ROI. В группе с edge не меньше 50% модель заявляет в среднем {pct(edge.loc['>=50%', 'average_claimed_edge'], signed=True)}, а ROI равен {pct(edge.loc['>=50%', 'roi'], signed=True)}. Интервал малой группы широк, но оценка edge и фактический ROI не близки.

![Калибровка и ROI](../results/false_edge_anatomy/calibration_vs_roi.png)

## 5. Closing-линия даёт смешанный сигнал

Средний CLV основной политики равен {pct(overall.average_clv, signed=True)}, но положительный CLV имеют только {pct(overall.positive_clv_share)} ставок. Нормализованная рыночная вероятность выбранного исхода меняется с {pct(overall.early_market_probability)} до {pct(overall.closing_market_probability)}, что намного меньше разрыва с `full`. Рынок слегка двигается к выбранным исходам в среднем, но не подтверждает масштаб заявленного edge.

## 6. Четыре матча, показывающие механизм

1. **Максимальный вклад xG.** **{xg_case.home} — {xg_case.away} {score(xg_case)}.** Модель и рынок выбрали `{xg_case.full_decision}`, но ставка ушла на `{xg_case.full_policy_selection}` за {dec(xg_case.full_policy_odds)}. xG поднял вероятность этого исхода с {pct(xg_case.baseline_probability_for_full_selection)} до {pct(xg_case.xg_probability_for_full_selection)}; Shapley-вклад в edge — {pct(xg_case.edge_component_xg, signed=True)}. Ставка проиграла, но её единичный исход не доказывает ложность edge.
2. **Максимальный вклад контекста.** **{context_case.home} — {context_case.away} {score(context_case)}.** Контекстная модель подняла вероятность `{context_case.full_policy_selection}` с {pct(context_case.baseline_probability_for_full_selection)} до {pct(context_case.context_probability_for_full_selection)}; вклад контекста в edge — {pct(context_case.edge_component_context, signed=True)}. Фактический исход `{context_case.target}` не совпал со ставкой.
3. **Максимальное усиление выбором.** **{lift_case.home} — {lift_case.away} {score(lift_case)}.** И `full`, и рынок выбрали `{lift_case.full_decision}`, но value-политика взяла `{lift_case.full_policy_selection}` за {dec(lift_case.full_policy_odds)}. Edge ставки — {pct(lift_case.full_policy_edge, signed=True)}, `selection_lift` — {pct(lift_case.selection_lift, signed=True)}. Даже положительный CLV {pct(lift_case.clv, signed=True)} не превратил одну ставку в выигрыш.
4. **Сенсация всё же происходит.** **{win_case.home} — {win_case.away} {score(win_case)}.** Ставка на `{win_case.full_policy_selection}` за {dec(win_case.full_policy_odds)} выиграла {dec(win_case.profit)} единицы при edge {pct(win_case.full_policy_edge, signed=True)}. Такие матчи объясняют яркие победы, но не отменяют агрегированный ROI.

## 7. Ответ на исследовательский вопрос

Отрицательный ROI не создан каким-то одним новым признаком. Он возникает из последовательности:

1. `baseline` уже систематически расходится с рыночной оценкой выбираемых исходов;
2. xG и контекст меняют это расхождение, но в среднем не являются его главным источником;
3. выбор максимального edge из трёх исходов систематически отбирает наиболее оптимистичную ошибку;
4. большой коэффициент умножает её до видимо большого edge;
5. на дистанции заявленная вероятность не подтверждается частотой, а edge — ROI.

Математически это похоже на **проклятие победителя**: из трёх шумных оценок система выбирает максимум, поэтому отобранная оценка оказывается систематически завышенной.

## Что разрешено делать дальше

На тех же матчах нельзя подбирать новый фильтр. Корректный следующий этап — взять рынок за baseline, моделировать только добавочную информацию и до начала будущей проверки зафиксировать калибровку и decision layer.

## Ограничения и воспроизводимость

Анализ ретроспективный, а многочисленные срезы не скорректированы за множественные сравнения. Shapley-вклады разлагают изменение выхода модели, но не изолируют причинное влияние признаков. Контрфактические политики не были заранее заданными торговыми стратегиями и используются только как диагностика.

```bash
.venv/bin/python src/false_edge_anatomy.py
.venv/bin/python src/write_false_edge_report.py
.venv/bin/python -m unittest discover -s tests
```

Протокол зафиксирован коммитом `fc9fe2d`. `results/false_edge_anatomy/run.json` хранит пороги, версии среды и SHA-256 входов и выходов. Полная построчная атрибуция, срезы, контрфактические политики и кейсбук опубликованы в `results/false_edge_anatomy/`.
"""
    REPORT.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
