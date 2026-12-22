"""Write the model-market conflict atlas report from saved artifacts."""
from __future__ import annotations

import json

import pandas as pd

from experiment import ROOT


RESULTS = ROOT / "results/market_conflicts"
PROTOCOL_COMMIT_SHORT = "114ec9a"


def decimal(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def percent(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def integer(value: float) -> str:
    return f"{int(value):,}".replace(",", " ")


def signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace(".", ",")


def row_for(table: pd.DataFrame, axis: str, value: object) -> pd.Series:
    return table[(table["axis"] == axis) & (table["value"].astype(str) == str(value))].iloc[0]


def state_table(metrics: pd.DataFrame) -> str:
    rows = []
    names = {"agreement": "Решения совпали", "conflict": "Решения конфликтуют"}
    for value in ["agreement", "conflict"]:
        row = row_for(metrics, "decision_state", value)
        rows.append(
            f"| {names[value]} | {integer(row['n_matches'])} | {percent(row['share_all_matches'])} | "
            f"{percent(row['full_accuracy'])} | {percent(row['early_market_accuracy'])} | "
            f"{percent(row['closing_market_accuracy'])} | {decimal(row['delta_log_loss_full_minus_early'], 4)} | "
            f"[{decimal(row['delta_ci95_low'], 4)}; {decimal(row['delta_ci95_high'], 4)}] |"
        )
    return "\n".join(rows)


def pair_table(matrix: pd.DataFrame) -> str:
    rows = []
    conflicts = matrix[matrix["decision_conflict"]].sort_values(
        "n_matches", ascending=False
    )
    for row in conflicts.itertuples(index=False):
        rows.append(
            f"| `{row.full_decision}` vs `{row.early_market_decision}` | "
            f"{integer(row.n_matches)} | {integer(row.model_right)} | "
            f"{integer(row.market_right)} | {integer(row.third_outcome)} | "
            f"{percent(row.full_accuracy)} | {percent(row.early_market_accuracy)} |"
        )
    return "\n".join(rows)


def overlap_table(bet_metrics: pd.DataFrame) -> str:
    rows = []
    labels = {
        "neither": "Оба основных решения и ставка согласны с рынком",
        "bet_only": "Основное решение согласно, value-ставка спорит",
        "both": "И основное решение, и ставка спорят",
    }
    for value in ["neither", "bet_only", "both"]:
        row = row_for(bet_metrics, "conflict_overlap", value)
        rows.append(
            f"| {labels[value]} | {integer(row['n_bets'])} | {percent(row['share_primary_bets'])} | "
            f"{decimal(row['average_odds'], 2)} | {percent(row['hit_rate'])} | "
            f"{signed(row['profit'])} | {percent(row['roi'])} | "
            f"[{percent(row['roi_ci95_low'])}; {percent(row['roi_ci95_high'])}] |"
        )
    return "\n".join(rows)


def strength_table(metrics: pd.DataFrame, bets: pd.DataFrame) -> str:
    rows = []
    for quartile in ["Q1", "Q2", "Q3", "Q4"]:
        conflict = row_for(metrics, "conflict_strength_quartile", quartile)
        bet = row_for(bets, "conflict_strength_quartile", quartile)
        rows.append(
            f"| {quartile} | {integer(conflict['n_matches'])} | "
            f"{percent(conflict['model_right_share'])} | {percent(conflict['market_right_share'])} | "
            f"{percent(conflict['third_outcome_share'])} | "
            f"{decimal(conflict['delta_log_loss_full_minus_early'], 4)} | "
            f"{integer(bet['n_bets'])} | {percent(bet['roi'])} |"
        )
    return "\n".join(rows)


def trust_table(metrics: pd.DataFrame) -> str:
    rows = []
    for tier in ["green", "yellow", "red"]:
        row = row_for(metrics, "trust_tier", tier)
        rows.append(
            f"| {tier} | {integer(row['n_matches'])} | {percent(row['conflict_rate_within_axis'])} | "
            f"{percent(row['model_right_share'])} | {percent(row['market_right_share'])} | "
            f"{percent(row['third_outcome_share'])} | "
            f"{decimal(row['delta_log_loss_full_minus_early'], 4)} |"
        )
    return "\n".join(rows)


def movement_table(metrics: pd.DataFrame) -> str:
    rows = []
    labels = {
        "toward_model": "Closing движется к модели",
        "stable": "Изменение меньше 1 п.п.",
        "away_from_model": "Closing уходит от модели",
    }
    for movement in ["toward_model", "stable", "away_from_model"]:
        row = row_for(metrics, "closing_movement", movement)
        rows.append(
            f"| {labels[movement]} | {integer(row['n_matches'])} | "
            f"{percent(row['model_right_share'])} | {percent(row['market_right_share'])} | "
            f"{percent(row['third_outcome_share'])} | {percent(row['closing_market_accuracy'])} |"
        )
    return "\n".join(rows)


def selected_case(casebook: pd.DataFrame, case_type: str) -> pd.Series:
    return casebook[
        (casebook["case_type"] == case_type) & (casebook["rank"] == 1)
    ].iloc[0]


def score(row: pd.Series) -> str:
    return f"{int(row['source_home_goals'])}:{int(row['source_away_goals'])}"


def probability(row: pd.Series, source: str, decision: str) -> float:
    return float(row[f"{source}_p_{decision}"])


def decision_case(row: pd.Series) -> str:
    full_probability = probability(row, "full", row["full_decision"])
    market_probability = probability(
        row, "early_market", row["early_market_decision"]
    )
    return (
        f"**{row['home']} — {row['away']} {score(row)}.** `full` выбрала "
        f"`{row['full_decision']}` ({percent(full_probability)}), ранний рынок — "
        f"`{row['early_market_decision']}` ({percent(market_probability)}); "
        f"уровень `{row['trust_tier']}`, результат конфликта — "
        f"`{row['conflict_resolution']}`."
    )


def bet_case(row: pd.Series) -> str:
    return (
        f"**{row['home']} — {row['away']} {score(row)}.** Основные решения модели и рынка: "
        f"`{row['full_decision']}` / `{row['early_market_decision']}`, value-политика выбрала "
        f"`{row['bet_selection']}` с edge {percent(row['bet_edge'])}; "
        f"результат ставки {signed(row['bet_profit'])} единицы."
    )


def report(
    frame: pd.DataFrame,
    metrics: pd.DataFrame,
    matrix: pd.DataFrame,
    bet_metrics: pd.DataFrame,
    casebook: pd.DataFrame,
    run: dict,
) -> str:
    conflict = row_for(metrics, "decision_state", "conflict")
    agreement = row_for(metrics, "decision_state", "agreement")
    conflict_bets = row_for(bet_metrics, "bet_conflict", "conflict")
    agreement_bets = row_for(bet_metrics, "bet_conflict", "agreement")
    bet_only = row_for(bet_metrics, "conflict_overlap", "bet_only")
    both = row_for(bet_metrics, "conflict_overlap", "both")
    strongest = row_for(metrics, "conflict_strength_quartile", "Q4")
    green = row_for(metrics, "trust_tier", "green")
    red = row_for(metrics, "trust_tier", "red")
    conflicts = frame[frame["decision_conflict"]]
    alignment = conflicts["closing_alignment"].value_counts()
    switched = conflicts[conflicts["closing_alignment"] == "switched_to_model"]
    switched_model_right = int(
        (switched["conflict_resolution"] == "model_right").sum()
    )
    decision_without_bet = int(
        (frame["decision_conflict"] & ~frame["primary_bet"]).sum()
    )
    model_case = selected_case(casebook, "model_right_market_wrong")
    market_case = selected_case(casebook, "market_right_model_wrong")
    third_case = selected_case(casebook, "third_outcome")
    win_case = selected_case(casebook, "largest_winning_conflict_bet")
    loss_case = selected_case(casebook, "highest_edge_losing_conflict_bet")

    return f"""# Атлас конфликтов модели и букмекерского рынка

**Дата:** 25.10.2026.

**Статус:** ретроспективная диагностика по протоколу v1.4, зафиксированному до расчёта атласа.

**Масштаб:** 3 198 матчей, 376 конфликтов основных решений и 2 208 ранее замороженных value-ставок. Модель не переобучалась, betting-политика не менялась.

## Результат в одном абзаце

Основное решение `full` и ранний рынок расходятся сравнительно редко — в {integer(conflict['n_matches'])} матчах, или {percent(conflict['share_all_matches'])}. В этих конфликтах рынок оказался прав {integer(run['resolution']['market_right'])} раз ({percent(conflict['market_right_share'])}), модель — {integer(run['resolution']['model_right'])} раз ({percent(conflict['model_right_share'])}), ещё {integer(run['resolution']['third_outcome'])} раз реализовался третий исход. Но основной экономический провал возникает позже: value-политика спорит с рынком уже в {integer(conflict_bets['n_bets'])} из 2 208 ставок. В {integer(bet_only['n_bets'])} случаях основные решения модели и рынка совпадали, однако максимальный `p × odds − 1` отправлял ставку на другой, обычно длинный исход; эта группа дала ROI {percent(bet_only['roi'])}. Следовательно, отрицательный результат создаёт не только классификация, а преобразование недостаточно откалиброванных вероятностей в «value».

![Обзор конфликтов](../results/market_conflicts/overview.png)

## 1. Конфликт решения: рынок выигрывает чаще

| Состояние | Матчей | Доля | Accuracy full | Accuracy раннего рынка | Accuracy closing | Δ log loss full − early | 95% интервал |
|---|---:|---:|---:|---:|---:|---:|---:|
{state_table(metrics)}

Когда argmax совпадает, `full` и ранний рынок имеют одинаковую accuracy {percent(agreement['full_accuracy'])}, но рынок всё равно лучше по log loss: модель иначе распределяет вероятность между тремя исходами. При прямом конфликте точность `full` падает до {percent(conflict['full_accuracy'])}, раннего рынка — до {percent(conflict['early_market_accuracy'])}, closing market — {percent(conflict['closing_market_accuracy'])}. Разница log loss `full − early` равна {decimal(conflict['delta_log_loss_full_minus_early'], 4)}, 95% недельный bootstrap [{decimal(conflict['delta_ci95_low'], 4)}; {decimal(conflict['delta_ci95_high'], 4)}].

Это объясняет общий benchmark двумя механизмами:

1. в 88,24% матчей стороны выбирают один исход, но рынок лучше калибрует его вероятность;
2. в 11,76% явных конфликтов рынок чаще выбирает правильную сторону.

## 2. Какие решения конфликтуют

| Full vs ранний рынок | Матчей | Права модель | Прав рынок | Третий исход | Accuracy full | Accuracy рынка |
|---|---:|---:|---:|---:|---:|---:|
{pair_table(matrix)}

Главный тип — `A vs H`: модель выбирает победу гостей, а рынок хозяев ({integer(matrix[(matrix['full_decision'] == 'A') & (matrix['early_market_decision'] == 'H')]['n_matches'].iloc[0])} матчей). Рынок выигрывает эту пару 88:58, ещё 63 матча заканчиваются ничьей. Обратный конфликт `H vs A` почти сбалансирован: 44 победы модели против 46 рынка.

Ничья почти отсутствует в качестве основного решения обеих сторон: `full` выбирает её только в 34 матчах, ранний рынок — в пяти. Поэтому существующая проблема ничьих не сводится к ошибке одной модели; она частично отражает структуру самого 1X2-рынка, где ничья редко является наиболее вероятным одиночным исходом.

## 3. Главный механизм убытка: решение и ставка — не одно и то же

| Тип конфликта | Ставок | Доля ставок | Средний коэффициент | Hit rate | Прибыль | ROI | 95% интервал ROI |
|---|---:|---:|---:|---:|---:|---:|---:|
{overlap_table(bet_metrics)}

Из {integer(conflict_bets['n_bets'])} конфликтных ставок только {integer(both['n_bets'])} одновременно являются конфликтами основного решения. Ещё {integer(bet_only['n_bets'])} — **bet-only conflict**: `full` и рынок называют одного фаворита, но value-формула выбирает другой исход из-за сочетания небольшой модельной вероятности и большого коэффициента. Оставшиеся {decision_without_bet} конфликта решений вообще не прошли порог ставки.

В bet-only группе средний коэффициент равен {decimal(bet_only['average_odds'], 2)}, hit rate — {percent(bet_only['hit_rate'])}; рынок оказался прав в {percent(bet_only['market_right_share'])} таких матчей. Это и есть «охота за длинным исходом»: вероятность модели может быть лишь немного выше рыночной, но умножение на большой коэффициент создаёт визуально огромный edge.

Если ставка совпадает с общим решением модели и рынка, ROI равен {percent(agreement_bets['roi'])}, а интервал [{percent(agreement_bets['roi_ci95_low'])}; {percent(agreement_bets['roi_ci95_high'])}] включает ноль. При споре ставки с рынком ROI падает до {percent(conflict_bets['roi'])}, интервал [{percent(conflict_bets['roi_ci95_low'])}; {percent(conflict_bets['roi_ci95_high'])}] целиком отрицателен.

## 4. Большой конфликт — не сильный сигнал

| Квартиль расхождения | Конфликтов | Права модель | Прав рынок | Третий исход | Δ log loss | Value-ставок | ROI ставок |
|---|---:|---:|---:|---:|---:|---:|---:|
{strength_table(metrics, bet_metrics)}

В первых трёх квартилях спор близок к неопределённому. В Q4 рынок прав уже в {percent(strongest['market_right_share'])} матчей, модель — только в {percent(strongest['model_right_share'])}; разница log loss достигает {decimal(strongest['delta_log_loss_full_minus_early'], 4)} с интервалом [{decimal(strongest['delta_ci95_low'], 4)}; {decimal(strongest['delta_ci95_high'], 4)}]. ROI value-ставок в Q4 равен {percent(row_for(bet_metrics, 'conflict_strength_quartile', 'Q4')['roi'])}.

Таким образом, сильное вероятностное расхождение не указывает на скрытую информацию модели. Наоборот, самая радикальная уверенность против рынка — наиболее опасная зона.

![Сила конфликта](../results/market_conflicts/conflict_strength.png)

## 5. Что добавляет паспорт доверия

| Уровень | Конфликтов | Доля внутри уровня | Права модель | Прав рынок | Третий исход | Δ log loss |
|---|---:|---:|---:|---:|---:|---:|
{trust_table(metrics)}

Красный паспорт действительно обнаруживает несогласие: в нём находится {integer(red['n_matches'])} из 376 конфликтов, а conflict rate достигает {percent(red['conflict_rate_within_axis'])}. У зелёного уровня конфликтуют только {integer(green['n_matches'])} из 1 959 матчей ({percent(green['conflict_rate_within_axis'])}).

Но редкие зелёные конфликты особенно показательны: рынок прав в {percent(green['market_right_share'])}, модель — лишь в {percent(green['model_right_share'])}. Это те случаи, где четыре родственные модели согласны между собой, но расходятся с внешним агрегатором информации. Паспорт хорошо обнаруживает внутреннюю неоднозначность, однако не защищает от общей уверенной ошибки.

## 6. Что сообщает движение closing-линии

| Движение вероятности исхода full | Матчей | Права модель | Прав ранний рынок | Третий исход | Accuracy closing |
|---|---:|---:|---:|---:|---:|
{movement_table(metrics)}

В {integer(alignment.get('stayed_with_early_market', 0))} из 376 конфликтов closing market сохранил раннее решение. К модели он переключился только в {integer(alignment.get('switched_to_model', 0))} случаях; в {switched_model_right} из них итог подтвердил модель. Ещё в {integer(alignment.get('third_decision', 0))} случаях closing выбрал третий исход.

Если closing-вероятность исхода модели растёт минимум на один процентный пункт, модель и ранний рынок оказываются правы почти одинаково часто. Если линия уходит от модели, рынок выигрывает заметно чаще. Движение содержит полезный диагностический сигнал, но остаётся наблюдаемым следствием новой информации, а не причинным объяснением.

![Срезы конфликтов](../results/market_conflicts/conflict_strata.png)

## 7. Пять матчей, раскрывающих механику

1. **Модель права при сильном конфликте.** {decision_case(model_case)} Такие случаи существуют и объясняют, почему нельзя механически заменить модель рынком в каждом матче.
2. **Рынок прав при сильном конфликте.** {decision_case(market_case)} Это пример опасной собственной уверенности против внешнего benchmark.
3. **Обе стороны проиграли третьему исходу.** {decision_case(third_case)} Конфликт H/A часто скрывает недооценённую ничью.
4. **Редкая крупная победа value-политики.** {bet_case(win_case)} Здесь основной прогноз `full` не спорил с рынком: сенсационный исход появился только на этапе максимизации edge.
5. **Максимальный ложный edge.** {bet_case(loss_case)} И модель, и рынок выбрали хозяев, но value-политика поставила на ничью. Именно этот переход, а не основной классификатор, создал edge 231,42%.

Кейсбук формируется механически по восьми заранее заданным типам. Отдельные сенсации объясняют механизм, но итог определяется частотами 111/151/114 и серией из 2 208 ставок.

## 8. Итоговая схема причин

Отрицательный ROI складывается из трёх уровней:

1. **Калибровка:** даже при одинаковом argmax рынок лучше распределяет вероятность между исходами.
2. **Прямой конфликт:** когда основные решения различаются, рынок выигрывает чаще, особенно при максимальном расхождении.
3. **Decision layer:** максимизация `p × odds − 1` создаёт ещё 1 076 конфликтов, которых не было в основном прогнозе, и систематически переводит ставку на длинный исход.

Это связывает предыдущие этапы проекта. Атлас ошибок показал общие слепые зоны, паспорт — внутреннюю устойчивость, market backtest — отсутствие прибыли, а новый атлас локализовал место поломки: **плохо откалиброванное вероятностное расхождение усиливается при переводе в решение о ставке**.

## 9. Что допустимо делать дальше

На этих 3 198 матчах нельзя подбирать новый фильтр вроде «ставить только при Q2» или «избегать bet-only конфликтов»: это будет использование результата атласа для оптимизации на той же выборке. Корректный следующий этап должен:

- считать рынок основной вероятностью;
- оценивать только добавочную информацию признаков проекта;
- отделить прогноз исхода от решения о ставке;
- зафиксировать правило до будущих матчей 2026/27;
- публиковать log loss и калибровку до ROI.

## Ограничения и воспроизводимость

Атлас ретроспективный, срезы многочисленны и не скорректированы за множественные сравнения. Closing movement наблюдаем и не раскрывает, какая информация изменила цену. Ни один прибыльный подотрезок не считается новой стратегией без проспективной проверки.

```bash
.venv/bin/python src/market_conflict_atlas.py
.venv/bin/python src/write_market_conflict_report.py
.venv/bin/python -m unittest discover -s tests
```

Протокол зафиксирован коммитом `{PROTOCOL_COMMIT_SHORT}`. `results/market_conflicts/run.json` хранит пороги, коммит протокола, версии среды и SHA-256 входов и выходов. Полная матчевая таблица, срезы, матрица решений и механический кейсбук опубликованы в `results/market_conflicts/`.
"""


def main() -> None:
    frame = pd.read_csv(RESULTS / "match_conflicts.csv")
    metrics = pd.read_csv(RESULTS / "conflict_metrics.csv")
    matrix = pd.read_csv(RESULTS / "decision_matrix.csv")
    bet_metrics = pd.read_csv(RESULTS / "bet_metrics.csv")
    casebook = pd.read_csv(RESULTS / "casebook.csv")
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    path = ROOT / "reports/model_market_conflict_atlas.md"
    path.write_text(
        report(frame, metrics, matrix, bet_metrics, casebook, run), encoding="utf-8"
    )
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
