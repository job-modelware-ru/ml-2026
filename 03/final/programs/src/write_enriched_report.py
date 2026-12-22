"""Generate the detailed causal xG and schedule-feature study report."""
from __future__ import annotations

import json

import pandas as pd

from experiment import ROOT


MODEL_NAMES = {
    "baseline": "Elo + форма",
    "xg": "Elo + форма + прошлые xG",
    "context": "Elo + форма + календарь",
    "full": "Полный набор",
}


def signed(value: float, digits: int = 5) -> str:
    return f"{value:+.{digits}f}"


def artifacts():
    result = ROOT / "results/enriched_features"
    return (
        pd.read_csv(result / "metrics.csv"),
        pd.read_csv(result / "comparisons.csv"),
        pd.read_csv(result / "strata.csv"),
        json.loads((result / "run.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "data/enriched_manifest.json").read_text(encoding="utf-8")),
    )


def aggregate_table(metrics: pd.DataFrame) -> str:
    mean = metrics.groupby("model").mean(numeric_only=True)
    rows = []
    for model in ["baseline", "xg", "context", "full"]:
        row = mean.loc[model]
        rows.append(
            f"| {MODEL_NAMES[model]} | {row.log_loss:.5f} | {row.brier:.5f} | "
            f"{row.ece_macro:.5f} | {row.accuracy:.2%} | {row.macro_f1:.4f} | "
            f"{row.recall_D:.2%} |"
        )
    return "\n".join(rows)


def comparison_table(comparison: pd.DataFrame) -> str:
    aggregate = comparison[comparison.scope == "equal_weight_folds"].set_index("candidate")
    rows = []
    for candidate in ["xg", "context", "full"]:
        row = aggregate.loc[candidate]
        rows.append(
            f"| {MODEL_NAMES[candidate]} | {signed(row.delta)} | "
            f"[{signed(row.ci95_low)}; {signed(row.ci95_high)}] | "
            f"[{signed(row.ci_bonferroni_low)}; {signed(row.ci_bonferroni_high)}] | "
            f"{'основное' if candidate == 'xg' else 'вторичное'} |"
        )
    return "\n".join(rows)


def fold_table(metrics: pd.DataFrame) -> str:
    wide = metrics.pivot(index=["league", "season"], columns="model", values="log_loss")
    rows = []
    for (league, season), row in wide.iterrows():
        rows.append(
            f"| {league} | {season} | {row.baseline:.5f} | "
            f"{signed(row.xg - row.baseline)} | {signed(row.context - row.baseline)} | "
            f"{signed(row.full - row.baseline)} |"
        )
    return "\n".join(rows)


def weekly_section() -> str:
    metrics, comparison, strata, run, manifest = artifacts()
    primary = comparison[comparison.primary].iloc[0]
    aggregate = comparison[comparison.scope == "equal_weight_folds"].set_index("candidate")
    xg_folds = metrics.pivot(index=["league", "season"], columns="model", values="log_loss")
    improved = int((xg_folds.xg < xg_folds.baseline).sum())
    promoted = strata[strata.stratum == "promoted_team"].set_index("value")
    return f"""## Дополнительный этап: причинные xG и календарные признаки

После подтверждающей проверки выполнен отдельный ретроспективный этап разработки по заранее записанному протоколу v0.9. Протокол опубликован коммитом [`91e29cf`](https://github.com/StKekc/football-ml-research/commit/{run['protocol_commit']}) **до расчёта новых модельных метрик**. Этот этап не является вторым независимым подтверждением: оценочные сезоны 2022/23–2024/25 уже исследовались ранее.

Из исходных FBref-файлов старого проекта импортированы xG для истории трёх лиг. Все **{manifest['normalized_rows']:,} матчей** точно совпали с текущими таблицами по лиге, сезону, дате, командам и счёту. xG заполнен у {manifest['xg_complete_rows']:,} матчей; единственный пропуск «Бохум — Гладбах» 18.03.2022 сохранён без подстановки. Признаки замораживаются на начало дня и используют только более ранние матчи.

Проверены четыре набора одной логистической модели в девяти последовательных разбиениях «лига × сезон». Выполнено {run['tuning_evaluations']} настроек, {run['evaluations']} оценок и сохранено {run['prediction_rows']:,} строк вероятностей для {run['evaluation_fixtures']:,} отдельных матчей.

| Набор | Средний log loss ↓ | Brier ↓ | Macro ECE ↓ | Accuracy | Macro F1 | Recall D |
|---|---:|---:|---:|---:|---:|---:|
{aggregate_table(metrics)}

Разность считается как кандидат минус прежний `baseline`; отрицательное значение лучше. Каждое из девяти разбиений имеет одинаковый вес.

| Кандидат | Δ log loss | 95% интервал | Интервал 98,33% | Статус |
|---|---:|---:|---:|---|
{comparison_table(comparison)}

Основной результат: **Δ xG = {signed(primary.delta)}**, 95% интервал **[{signed(primary.ci95_low)}; {signed(primary.ci95_high)}]**. xG дал меньший log loss в {improved} из 9 разбиений, но верхняя граница общего интервала положительна. Поэтому **основная гипотеза не подтверждена**. Полный набор имеет лучшее точечное значение, Δ = {signed(aggregate.loc['full'].delta)}, но это вторичное сравнение, и его 95% интервал также включает ноль.

Описательный разбор показывает неоднородность. В матчах без новичка лиги Δ xG = {signed(promoted.loc['none'].delta_log_loss)}, а при участии хотя бы одного новичка — {signed(promoted.loc['at_least_one'].delta_log_loss)}. Это не доказывает причинный механизм, но указывает, что короткая или нерелевантная история команды может ограничивать пользу xG.

Добавлено 11 тестов импорта, причинности, календарных признаков, хронологии, метрик и bootstrap; полный набор проекта — **40 тестов**. Все прошли. Подробный разбор: `reports/enriched_features_study.md`; артефакты: `results/enriched_features/`.
""".replace("6,396", "6 396").replace("6,395", "6 395").replace("12,792", "12 792").replace("3,198", "3 198")


def detailed_report() -> str:
    metrics, comparison, strata, run, manifest = artifacts()
    primary = comparison[comparison.primary].iloc[0]
    aggregate = comparison[comparison.scope == "equal_weight_folds"].set_index("candidate")
    league_xg = comparison[(comparison.candidate == "xg") & comparison.scope.str.startswith("league:")].set_index("scope")
    season_full = comparison[(comparison.candidate == "full") & comparison.scope.str.startswith("season:")].set_index("scope")
    promoted = strata[strata.stratum == "promoted_team"].set_index("value")
    depth = strata[strata.stratum == "xg_depth"].set_index("value")
    congestion = strata[strata.stratum == "league_match_congestion"].set_index("value")
    return f"""# Исследование причинных xG и календарных признаков

Дата запуска: 18.10.2026. Команда 3. Протокол v0.9 зафиксирован до расчёта результатов коммитом [`91e29cf`](https://github.com/StKekc/football-ml-research/commit/{run['protocol_commit']}).

## Статус исследования

Это крупный ретроспективный этап разработки признаков, а не независимая подтверждающая проверка. Сезоны 2022/23–2024/25 уже использовались в предыдущих экспериментах. Поэтому результат оценивает полезность направления и качество реализации, но сам по себе не подтверждает обобщение на будущие сезоны.

## Данные и аудит

Использованы АПЛ, Бундеслига и Ла Лига 2019/20–2024/25: **{manifest['normalized_rows']:,} матчей**. xG импортирован из исходных файлов старого проекта на коммите `{manifest['source_commit']}`. Все матчи точно совпали с действующими таблицами по лиге, сезону, дате, хозяевам, гостям и счёту; необъяснённых расхождений и дубликатов нет.

xG заполнен у {manifest['xg_complete_rows']:,} матчей из {manifest['normalized_rows']:,}. Единственный пропуск — «Бохум — Гладбах», 18.03.2022. Этот матч обновляет Elo и обычную форму, но не xG-историю обеих команд; фактические голы не используются как замена xG.

## Признаки и защита от утечки

- `baseline`: Elo, очки, забитые и пропущенные голы за последние пять матчей, глубина истории;
- `xg`: baseline и средние созданные/допущенные xG за пять последних матчей с доступным xG;
- `context`: baseline, дни после предыдущего матча лиги, число матчей лиги за предыдущие 14 дней и статус новичка;
- `full`: объединение всех перечисленных признаков.

Все признаки замораживаются на начало календарного дня. Матчи текущего дня обновляют историю только после формирования признаков всех матчей этого дня. Тесты подтвердили, что изменение текущих и будущих результатов или xG не меняет уже сформированные признаки. Прежние пять baseline-признаков воспроизводятся точно.

## Дизайн оценки

Для каждой лиги использованы три последовательных тестовых сезона: 2022/23, 2023/24 и 2024/25. Предыдущий сезон служит validation, более ранние — первичным обучением. Для каждой группы и разбиения `C` выбирается из `{{0.1, 1, 10}}`, затем модель переобучается на всей доступной истории до тестового сезона.

Итого: {run['tuning_evaluations']} результатов настройки, {run['evaluations']} оценок, {run['prediction_rows']:,} строк вероятностей и {run['evaluation_fixtures']:,} уникальных оценочных матчей. Основная величина — среднее девяти парных разностей log loss. Интервалы рассчитаны 5 000-кратным стратифицированным bootstrap календарных недель, seed 42.

## Сводные результаты

| Набор | Средний log loss ↓ | Brier ↓ | Macro ECE ↓ | Accuracy | Macro F1 | Recall D |
|---|---:|---:|---:|---:|---:|---:|
{aggregate_table(metrics)}

| Кандидат | Δ log loss | 95% интервал | Интервал 98,33% | Роль |
|---|---:|---:|---:|---|
{comparison_table(comparison)}

**Основная гипотеза не подтверждена.** Добавление прошлых xG дало точечное улучшение **{signed(primary.delta)}**, но 95% интервал **[{signed(primary.ci95_low)}; {signed(primary.ci95_high)}]** включает ноль. Наблюдения совместимы как с небольшим полезным эффектом, так и с отсутствием устойчивого выигрыша.

Полный набор показал наилучшую точечную оценку: Δ = {signed(aggregate.loc['full'].delta)}, 95% интервал [{signed(aggregate.loc['full'].ci95_low)}; {signed(aggregate.loc['full'].ci95_high)}]. Однако `full` был вторичным сравнением, а интервал также пересекает ноль. Календарный контекст отдельно дал Δ = {signed(aggregate.loc['context'].delta)} с интервалом [{signed(aggregate.loc['context'].ci95_low)}; {signed(aggregate.loc['context'].ci95_high)}].

## Устойчивость по лигам и сезонам

| Лига | Сезон | Baseline log loss | Δ xG | Δ context | Δ full |
|---|---|---:|---:|---:|---:|
{fold_table(metrics)}

xG улучшил log loss в 6 из 9 разбиений. Средняя описательная разность была отрицательной во всех лигах: АПЛ {signed(league_xg.loc['league:epl'].delta)}, Бундеслига {signed(league_xg.loc['league:bundesliga'].delta)}, Ла Лига {signed(league_xg.loc['league:laliga'].delta)}. Только обычный 95% интервал АПЛ едва оказался ниже нуля; скорректированный интервал уже пересекает ноль, поэтому это не отдельное подтверждение.

Наиболее выраженное точечное улучшение полного набора появилось в 2024/25: Δ = {signed(season_full.loc['season:2024-2025'].delta)}, 95% интервал [{signed(season_full.loc['season:2024-2025'].ci95_low)}; {signed(season_full.loc['season:2024-2025'].ci95_high)}]. В 2022/23 полный набор был хуже baseline. Такая смена знака — главный аргумент против слишком сильного общего вывода.

## Описательные срезы

- При полной xG-истории глубиной 5 матчей: n={int(depth.loc['5'].n_matches)}, Δ={signed(depth.loc['5'].delta_log_loss)}. Срезы глубины 0–2 и 3–4 содержат лишь {int(depth.loc['0-2'].n_matches)} и {int(depth.loc['3-4'].n_matches)} матчей, поэтому отдельно не интерпретируются.
- Без новичка лиги: n={int(promoted.loc['none'].n_matches)}, Δ={signed(promoted.loc['none'].delta_log_loss)}. При участии новичка: n={int(promoted.loc['at_least_one'].n_matches)}, Δ={signed(promoted.loc['at_least_one'].delta_log_loss)}.
- При двух и более матчах лиги за предыдущие 14 дней хотя бы у одной команды: n={int(congestion.loc['at_least_two'].n_matches)}, Δ={signed(congestion.loc['at_least_two'].delta_log_loss)}; при нуле или одном — {signed(congestion.loc['zero_or_one'].delta_log_loss)}.

Срезы описательные, без отдельного предварительного критерия и без контроля всех возможных различий. Их назначение — формировать будущие гипотезы, а не объявлять найденный механизм.

## Вывод

Прошлые xG выглядят полезным направлением: они немного улучшили все средние вероятностные метрики и чаще помогали, чем вредили. Но заранее заданный критерий не выполнен, а эффект меняется между лигами и сезонами. Наиболее разумный практический кандидат для будущей проверки — полный набор xG + календарь, выбранный здесь только как гипотеза разработки, не как подтверждённый победитель.

Для следующего строгого теста нужны новые матчи с сопоставимым xG, полностью зарезервированные до фиксации модели. В будущем протоколе следует отдельно решить, как обрабатывать новичков лиги и доступность матчей кубков/еврокубков для календарных признаков.

## Ограничения

- xG — оценка поставщика, методика которой могла меняться между сезонами.
- Календарные признаки видят только матчи чемпионата, а не полный игровой график.
- Оценочные сезоны уже изучались; результат ретроспективный.
- Bootstrap по неделям не устраняет всю зависимость матчей одной команды.
- Описательные срезы не являются отдельными подтверждающими проверками.
- Перед публичным распространением таблицы xG необходимо отдельно установить условия источника данных.

## Воспроизводимость

Артефакты находятся в `results/enriched_features/`: настройка, разбиения, метрики, вероятности, сравнения, срезы, график и паспорт запуска. Аудит данных — `data/enriched_manifest.json`; код — `src/import_enriched_data.py` и `src/enriched_features_experiment.py`.

После установки зависимостей: `python src/import_enriched_data.py --source-repository <путь-к-старому-репозиторию>`, `python src/enriched_features_experiment.py`, `python -m unittest discover -s tests`, `python src/write_enriched_report.py`. Полный набор — 40 тестов; все прошли.
""".replace("6,396", "6 396").replace("6,395", "6 395").replace("12,792", "12 792").replace("3,198", "3 198")


def main() -> None:
    destination = ROOT / "reports/enriched_features_study.md"
    destination.write_text(detailed_report(), encoding="utf-8")
    print(f"Wrote {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
