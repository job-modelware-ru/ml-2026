"""Write the research report for the prediction trust passport."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiment import ROOT


RESULTS = ROOT / "results/prediction_trust"
PROTOCOL_COMMIT_SHORT = "e29fd4e"


def decimal(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def integer(value: float) -> str:
    return f"{int(value):,}".replace(",", " ")


def model_probabilities(row: pd.Series, model: str = "full") -> str:
    return "/".join(percent(row[f"{model}_p_{label}"], 0) for label in ["A", "D", "H"])


def selected_case(casebook: pd.DataFrame, case_type: str) -> pd.Series:
    return casebook[(casebook["case_type"] == case_type) & (casebook["rank"] == 1)].iloc[0]


def case_line(title: str, row: pd.Series) -> str:
    score = f"{int(row['home_goals'])}:{int(row['away_goals'])}"
    decisions = "/".join(str(row[f"{model}_decision"]) for model in ["baseline", "xg", "context", "full"])
    return (
        f"| {title} | {row['home']} — {row['away']} {score} | {row['target']} | "
        f"{model_probabilities(row)} | {decisions} | {row['trust_tier']} | "
        f"{decimal(row['full_margin'])} |"
    )


def report(
    passport: pd.DataFrame,
    tiers: pd.DataFrame,
    curve: pd.DataFrame,
    warnings: pd.DataFrame,
    casebook: pd.DataFrame,
) -> str:
    tier = tiers.set_index("trust_tier")
    primary = curve[curve["strategy"] == "consensus_margin"].set_index("requested_coverage")
    warning = warnings.set_index("signal")
    green_errors = int(tier.loc["green", "n_errors"])
    total_errors = int(tier.loc["overall", "n_errors"])
    confident_errors = int(tier.loc["overall", "n_confident_errors"])
    red_lift = tier.loc["red", "captured_error_share"] / tier.loc["red", "coverage"]
    green = selected_case(casebook, "green_failure")
    caught = selected_case(casebook, "red_caught_error")
    false_alarm = selected_case(casebook, "red_false_alarm")

    coverage_rows = []
    for coverage in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1]:
        row = primary.loc[coverage]
        coverage_rows.append(
            f"| {percent(row['coverage'], 0)} | {integer(row['n_matches'])} | "
            f"{percent(row['full_accuracy'], 2)} | {percent(row['full_error_rate'], 2)} | "
            f"{percent(row['rejected_error_share'], 1)} |"
        )
    coverage_table = "\n".join(coverage_rows)

    strategy_rows = []
    names = {
        "consensus_margin": "Консенсус → запас",
        "confidence": "Только максимальная вероятность",
        "margin": "Только запас",
        "low_jsd": "Только согласие вероятностей",
    }
    for strategy, name in names.items():
        selected = curve[curve["strategy"] == strategy].set_index("requested_coverage")
        strategy_rows.append(
            f"| {name} | {percent(selected.loc[0.8, 'full_accuracy'], 2)} | "
            f"{percent(selected.loc[0.5, 'full_accuracy'], 2)} |"
        )
    strategy_table = "\n".join(strategy_rows)

    warning_rows = []
    warning_names = {
        "passport_risk_percentile": "Порядок паспорта",
        "one_minus_confidence": "Низкая максимальная вероятность",
        "one_minus_margin": "Малый запас",
        "normalized_entropy": "Энтропия `full`",
        "red_warning": "Красный уровень",
        "ensemble_jsd": "Расхождение вероятностей",
        "decision_disagreement": "Расхождение решений",
        "chosen_probability_range": "Размах выбранного исхода",
    }
    for signal in warnings.sort_values("roc_auc_error", ascending=False)["signal"]:
        row = warning.loc[signal]
        warning_rows.append(
            f"| {warning_names[signal]} | {decimal(row['roc_auc_error'])} | "
            f"{decimal(row['average_precision_error'])} | {percent(row['top_10pct_error_rate'])} |"
        )
    warning_table = "\n".join(warning_rows)

    return f"""# Паспорт доверия предматчевого прогноза

**Дата:** 25.10.2026.

**Статус:** ретроспективная разработка по протоколу v1.2, зафиксированному до расчёта.

**Масштаб:** 3 198 матчей, четыре существующие модели, без переобучения и без использования результата матча при присвоении уровня.

## Результат в одном абзаце

Паспорт действительно отделил относительно устойчивые прогнозы от неоднозначных: зелёный уровень охватил {integer(tier.loc['green', 'n_matches'])} матчей с accuracy {percent(tier.loc['green', 'full_accuracy'], 2)}, красный — {integer(tier.loc['red', 'n_matches'])} матча с accuracy {percent(tier.loc['red', 'full_accuracy'], 2)} при общей accuracy {percent(tier.loc['overall', 'full_accuracy'], 2)}. При сохранении 80% наиболее устойчивых прогнозов accuracy выросла до {percent(primary.loc[0.8, 'full_accuracy'], 2)}, а при сохранении 50% — до {percent(primary.loc[0.5, 'full_accuracy'], 2)}. Однако паспорт обнаружил собственную принципиальную границу: все {integer(confident_errors)} уверенных ошибок `full` оказались зелёными, потому что четыре родственные модели единогласно повторили одну ошибку. Следовательно, паспорт измеряет **согласованность и неоднозначность**, но не гарантирует истинность.

![Обзор уровней доверия](../results/prediction_trust/overview.png)

## 1. Что находится в паспорте

Паспорт рассчитывается в момент получения прогноза. Фактический исход не участвует ни в одном из правил:

| Поле | Смысл |
|---|---|
| Вероятности A/D/H | Полное распределение `full`, а не только один класс |
| Запас | Разница между первой и второй вероятностями |
| Голоса моделей | Сколько из `baseline`, `xg`, `context`, `full` поддержали решение `full` |
| Энтропия | Насколько распределение близко к неопределённому |
| Jensen–Shannon divergence | Насколько различаются четыре набора вероятностей |
| Уровень | Зелёный, жёлтый или красный по замороженным порогам |
| Причина | `small_margin`, `split_decision`, `majority_support` или устойчивое единогласие |

Правила просты: зелёный требует единогласия и запаса не менее 0,20; красный назначается при запасе меньше 0,10 или поддержке решения `full` не более чем двумя моделями; остальные матчи жёлтые.

## 2. Насколько различаются уровни

| Уровень | Матчей | Покрытие | Accuracy | 95% недельный интервал | Доля всех ошибок | Ничьи |
|---|---:|---:|---:|---:|---:|---:|
| Зелёный | {integer(tier.loc['green', 'n_matches'])} | {percent(tier.loc['green', 'coverage'])} | {percent(tier.loc['green', 'full_accuracy'], 2)} | [{percent(tier.loc['green', 'accuracy_ci95_low'], 1)}; {percent(tier.loc['green', 'accuracy_ci95_high'], 1)}] | {percent(tier.loc['green', 'captured_error_share'])} | {percent(tier.loc['green', 'actual_draw_share'])} |
| Жёлтый | {integer(tier.loc['yellow', 'n_matches'])} | {percent(tier.loc['yellow', 'coverage'])} | {percent(tier.loc['yellow', 'full_accuracy'], 2)} | [{percent(tier.loc['yellow', 'accuracy_ci95_low'], 1)}; {percent(tier.loc['yellow', 'accuracy_ci95_high'], 1)}] | {percent(tier.loc['yellow', 'captured_error_share'])} | {percent(tier.loc['yellow', 'actual_draw_share'])} |
| Красный | {integer(tier.loc['red', 'n_matches'])} | {percent(tier.loc['red', 'coverage'])} | {percent(tier.loc['red', 'full_accuracy'], 2)} | [{percent(tier.loc['red', 'accuracy_ci95_low'], 1)}; {percent(tier.loc['red', 'accuracy_ci95_high'], 1)}] | {percent(tier.loc['red', 'captured_error_share'])} | {percent(tier.loc['red', 'actual_draw_share'])} |

Красный уровень содержит {percent(tier.loc['red', 'coverage'])} матчей и {percent(tier.loc['red', 'captured_error_share'])} всех ошибок: концентрация ошибок в {decimal(red_lift, 2)} раза выше равномерной. Но предупреждение далеко не идеально — {integer(tier.loc['red', 'n_matches'] - tier.loc['red', 'n_errors'])} красных матча закончились правильным решением. Цвет показывает относительный риск, а не знание результата.

Зелёный уровень тоже нельзя называть безопасным: в нём осталось {green_errors} из {total_errors} ошибок. Его преимущество состоит только в более высокой исторической частоте правильного ответа.

## 3. Цена отказа от прогноза

Основная стратегия сначала оставляет матчи с большей поддержкой решения `full`, затем с большим запасом, уверенностью и меньшим расхождением вероятностей.

| Покрытие | Оставлено матчей | Accuracy | Error rate | Доля ошибок в отклонённых матчах |
|---:|---:|---:|---:|---:|
{coverage_table}

![Кривая покрытия и риска](../results/prediction_trust/coverage_risk.png)

При покрытии 80% система отклоняет примерно каждый пятый матч и вместе с ним убирает {percent(primary.loc[0.8, 'rejected_error_share'])} всех ошибок. При покрытии 50% отбрасывается половина матчей и {percent(primary.loc[0.5, 'rejected_error_share'])} ошибок. Рост качества реален только для оставшейся подвыборки; он не означает, что исходы отклонённых матчей решены другим способом.

## 4. Что действительно предсказывает ошибку

| Сигнал риска | ROC AUC | Average precision | Ошибки в самых рискованных 10% |
|---|---:|---:|---:|
{warning_table}

![Карта неопределённости](../results/prediction_trust/uncertainty_map.png)

ROC AUC порядка паспорта равен {decimal(warning.loc['passport_risk_percentile', 'roc_auc_error'])}: это полезный, но умеренный сигнал. Простые величины `full` — уверенность, запас и энтропия — дают почти тот же результат. Расхождение решений и Jensen–Shannon divergence находятся лишь немного выше случайного уровня 0,5.

Сравнение стратегий подтверждает тот же вывод:

| Ранжирование | Accuracy при 80% | Accuracy при 50% |
|---|---:|---:|
{strategy_table}

Четыре модели основаны на близкой постановке и общих данных. Их согласие не даёт эффекта независимого экспертного голосования; основную полезную информацию несёт собственная неопределённость `full`.

## 5. Главный отрицательный результат: общая слепая зона

У `full` было {integer(confident_errors)} ошибок с максимальной вероятностью не менее 0,60. Красный уровень не поймал ни одной: все они имели большой запас и единогласную поддержку четырёх моделей. Среди них Augsburg — Bayern 1:0, Real Madrid — Girona 1:1 и Barcelona — Las Palmas 1:2.

Это пример **common-mode failure**: несколько систем выглядят как независимая проверка, но повторяют одно смещение из-за общих данных, признаков и семейства моделей. Поэтому практическая подпись зелёного уровня должна быть «устойчивый прогноз», а не «надёжный прогноз» или «гарантия».

## 6. Три показательных паспорта

Решения моделей перечислены как `baseline/xg/context/full`, вероятности — как `A/D/H`.

| Тип | Матч | Факт | Вероятности full | Решения моделей | Уровень | Запас |
|---|---|:---:|---:|---:|---:|---:|
{case_line('Красный поймал ошибку', caught)}
{case_line('Красная ложная тревога', false_alarm)}
{case_line('Зелёный пропустил ошибку', green)}

- **Alavés — Osasuna 1:1:** вероятности почти равны, а решение `full` не поддержано остальными моделями. Красное предупреждение соответствует реальной неоднозначности.
- **West Ham — Brentford 0:1:** прогноз был правильным, несмотря на красный уровень. Воздержание снижает риск только статистически и иногда удаляет полезный ответ.
- **Augsburg — Bayern 1:0:** четыре модели единогласно и уверенно выбрали гостей. Паспорт признал прогноз устойчивым, но устойчивость была устойчивостью общей ошибки.

## 7. Практическое правило использования

- **Зелёный:** можно показывать один основной исход, обязательно сохраняя все три вероятности.
- **Жёлтый:** показывать основной исход как слабое предпочтение и подчёркивать альтернативу.
- **Красный:** не выдавать один исход без предупреждения; показывать распределение или формулировку «модель не различает сценарии».

Паспорт не следует использовать для сокрытия неудобных матчей из отчётности. Полная метрика на 100% покрытия остаётся основной, а селективные значения публикуются только вместе с покрытием.

## 8. Ограничения и следующая проверка

Пороги зафиксированы до текущего расчёта, но сами исторические сезоны уже изучались раньше. Поэтому это ретроспективная разработка, не независимое подтверждение. Модели коррелированы, красный уровень ловит главным образом неоднозначность, а зелёный не обнаруживает уверенные общие ошибки.

Следующая проверка должна сохранить пороги 0,10 и 0,20 без изменений и измерить на будущих матчах одновременно покрытие, accuracy уровней и число уверенных зелёных ошибок. Отдельное правило для общих слепых зон можно разрабатывать только новым протоколом, не переписывая паспорт v1.2.

## Воспроизводимость

```bash
.venv/bin/python src/prediction_trust.py
.venv/bin/python src/write_prediction_trust_report.py
.venv/bin/python -m unittest discover -s tests
```

Протокол зафиксирован коммитом `{PROTOCOL_COMMIT_SHORT}`. `results/prediction_trust/run.json` хранит пороги, происхождение, версии среды, контрольные суммы входов и всех опубликованных артефактов.
"""


def main() -> None:
    passport = pd.read_csv(RESULTS / "passport.csv")
    tiers = pd.read_csv(RESULTS / "tier_metrics.csv")
    curve = pd.read_csv(RESULTS / "coverage_risk.csv")
    warnings = pd.read_csv(RESULTS / "warning_metrics.csv")
    casebook = pd.read_csv(RESULTS / "casebook.csv")
    path = ROOT / "reports/prediction_trust_passport.md"
    path.write_text(report(passport, tiers, curve, warnings, casebook), encoding="utf-8")
    print(path.relative_to(ROOT))

    from write_error_atlas_report import main as refresh_weekly_reports

    refresh_weekly_reports()


if __name__ == "__main__":
    main()
