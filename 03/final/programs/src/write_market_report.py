"""Write the model-versus-market research report from saved artifacts."""
from __future__ import annotations

import json

import pandas as pd

from experiment import ROOT


RESULTS = ROOT / "results/market_backtest"
PROTOCOL_COMMIT_SHORT = "8ea5b54"


def decimal(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def percent(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def integer(value: float) -> str:
    return f"{int(value):,}".replace(",", " ")


def signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace(".", ",")


def probability_table(metrics: pd.DataFrame) -> str:
    labels = {
        "baseline": "Baseline",
        "full": "Full",
        "early_market": "Ранний рынок",
        "closing_market": "Closing market",
    }
    overall = metrics[metrics["scope"] == "overall"].set_index("model")
    rows = []
    for model in labels:
        row = overall.loc[model]
        rows.append(
            f"| {labels[model]} | {percent(row['accuracy'])} | "
            f"{decimal(row['log_loss'], 4)} | {decimal(row['brier'], 4)} | "
            f"{percent(row['top_label_ece'])} |"
        )
    return "\n".join(rows)


def strategy_table(metrics: pd.DataFrame) -> str:
    labels = {
        "full_value_5pct": "Full, edge ≥ 5% — основная",
        "baseline_value_5pct": "Baseline, edge ≥ 5%",
        "full_value_5pct_green_only": "Full, edge ≥ 5%, только зелёные",
        "market_favorite": "Фаворит раннего рынка",
    }
    indexed = metrics.set_index("strategy")
    rows = []
    for strategy, label in labels.items():
        row = indexed.loc[strategy]
        rows.append(
            f"| {label} | {integer(row['n_bets'])} | {percent(row['coverage'])} | "
            f"{signed(row['profit'])} | {percent(row['roi'])} | "
            f"[{percent(row['roi_ci95_low'])}; {percent(row['roi_ci95_high'])}] | "
            f"{percent(row['average_clv'])} | {decimal(row['max_drawdown'], 2)} |"
        )
    return "\n".join(rows)


def sensitivity_table(metrics: pd.DataFrame) -> str:
    indexed = metrics.set_index("strategy")
    rows = []
    names = [("0pct", "0%"), ("2p5pct", "2,5%"), ("5pct", "5%"), ("10pct", "10%")]
    for suffix, label in names:
        baseline = indexed.loc[f"baseline_value_{suffix}"]
        full = indexed.loc[f"full_value_{suffix}"]
        rows.append(
            f"| {label} | {integer(baseline['n_bets'])} | {percent(baseline['roi'])} | "
            f"{integer(full['n_bets'])} | {percent(full['roi'])} |"
        )
    return "\n".join(rows)


def strata_table(strata: pd.DataFrame, axis: str) -> str:
    rows = []
    for row in strata[strata["axis"] == axis].itertuples(index=False):
        rows.append(
            f"| {row.value} | {integer(row.n_bets)} | {percent(row.roi)} | "
            f"[{percent(row.roi_ci95_low)}; {percent(row.roi_ci95_high)}] | "
            f"{percent(row.average_edge)} | {percent(row.average_clv)} |"
        )
    return "\n".join(rows)


def edge_table(strata: pd.DataFrame) -> str:
    rows = []
    for row in strata[strata["axis"] == "edge_quartile"].itertuples(index=False):
        rows.append(
            f"| {row.value} | {integer(row.n_bets)} | {percent(row.average_model_probability)} | "
            f"{percent(row.average_break_even_probability)} | {percent(row.hit_rate)} | "
            f"{percent(row.average_edge)} | {percent(row.roi)} |"
        )
    return "\n".join(rows)


def case(casebook: pd.DataFrame, case_type: str) -> pd.Series:
    return casebook[
        (casebook["case_type"] == case_type) & (casebook["rank"] == 1)
    ].iloc[0]


def case_description(row: pd.Series) -> str:
    score = f"{int(row['source_home_goals'])}:{int(row['source_away_goals'])}"
    return (
        f"**{row['home']} — {row['away']} {score}.** Модель выбрала `{row['selection']}` "
        f"с вероятностью {percent(row['model_probability'])}; ранний рынок давал этому исходу "
        f"{percent(row['early_market_probability'])} и коэффициент {decimal(row['early_odds'], 2)}. "
        f"Заявленный edge — {percent(row['edge'])}, CLV — {percent(row['clv'])}, "
        f"результат ставки — {signed(row['profit'])} единицы."
    )


def report(
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    strategies: pd.DataFrame,
    strata: pd.DataFrame,
    bets: pd.DataFrame,
    casebook: pd.DataFrame,
    run: dict,
) -> str:
    overall = metrics[metrics["scope"] == "overall"].set_index("model")
    comparison = comparisons[
        (comparisons["scope"] == "overall")
        & (comparisons["comparison"] == "full_minus_closing_market")
    ].iloc[0]
    strategy = strategies.set_index("strategy")
    primary = strategy.loc["full_value_5pct"]
    favorite = strategy.loc["market_favorite"]
    primary_bets = bets[bets["strategy"] == "full_value_5pct"]
    disagreement = primary_bets.groupby("disagrees_with_early_market").agg(
        n=("profit", "size"),
        profit=("profit", "sum"),
        roi=("profit", "mean"),
        edge=("edge", "mean"),
        clv=("clv", "mean"),
    )
    green = strata[(strata["axis"] == "trust_tier") & (strata["value"] == "green")].iloc[0]
    red = strata[(strata["axis"] == "trust_tier") & (strata["value"] == "red")].iloc[0]
    winner = case(casebook, "largest_wins")
    largest_miss = case(casebook, "highest_edge_losses")
    clv_miss = case(casebook, "best_clv")
    median_clv = float(primary_bets["clv"].median())

    return f"""# Модель против букмекерского рынка

**Дата:** 25.10.2026.

**Статус:** исторический paper backtest по протоколу v1.3, зафиксированному отдельным коммитом до загрузки полного набора коэффициентов и расчёта ROI.

**Масштаб:** 3 198 матчей, три лиги, три сезона, 100% покрытие коэффициентами, модели не переобучались.

## Результат в одном абзаце

Рынок оказался сильнее модели и как вероятностный прогноз, и как экономический фильтр. Closing market получил log loss {decimal(overall.loc['closing_market', 'log_loss'], 4)} против {decimal(overall.loc['full', 'log_loss'], 4)} у `full`; разница `full − market` равна {signed(comparison['delta_log_loss'], 5)}, 95% недельный bootstrap [{signed(comparison['ci95_low'], 5)}; {signed(comparison['ci95_high'], 5)}] и целиком находится выше нуля. Основная заранее заданная стратегия `full`, edge ≥ 5%, сделала {integer(primary['n_bets'])} ставок и получила прибыль {signed(primary['profit'])} условных единиц, ROI {percent(primary['roi'])}, 95% интервал [{percent(primary['roi_ci95_low'])}; {percent(primary['roi_ci95_high'])}]. Критерий прибыльности не выполнен. Главный вывод этапа: высокая уверенность модели и большой расчётный edge не равны реальному преимуществу над рынком; модель систематически завышает вероятность именно там, где сильнее всего спорит с ценой.

![Сравнение качества вероятностей](../results/market_backtest/probability_benchmark.png)

## 1. Почему это продолжение всей работы, а не ещё одна модель

На этом этапе ничего не обучалось заново. Использованы те же вневыборочные вероятности, на которых строились атлас ошибок и паспорт доверия. Предыдущие этапы дали необходимые части единого контура:

1. аудит утечки установил, какие данные допустимы до матча;
2. временная проверка дала честные сохранённые вероятности;
3. перенос расширил вывод на АПЛ, Бундеслигу и Ла Лигу;
4. xG и календарь сформировали текущую модель `full`;
5. атлас показал системные ошибки и общие слепые зоны;
6. паспорт отделил устойчивые решения от неоднозначных;
7. рынок теперь задаёт внешний стандарт: достаточно ли информации в вероятностях, чтобы превзойти цену, уже агрегирующую публичные ожидания.

Поэтому исследовательский объект сменился: проверяется не «угадывает ли модель отдельный матч», а **есть ли у неё измеримое преимущество на длинной серии решений**.

## 2. Данные рынка и честная цена сделки

Для девяти комбинаций лига × сезон загружены CSV [Football-Data.co.uk](https://www.football-data.co.uk/downloadm.php). Все {integer(run['coverage']['complete_odds_matches'])} матчей точно соединены с прогнозами; даты, команды, счета и исходы совпали, пропусков нет.

- Цена paper-ставки: ранние `B365H/D/A`, собираемые источником заранее по расписанию.
- Вероятностный benchmark: средние closing-коэффициенты `AvgCH/AvgCD/AvgCA` после удаления маржи.
- CLV: ранний коэффициент Bet365 относительно closing-коэффициента того же букмекера.
- Средний overround ранней линии — {percent(run['market']['mean_early_overround'])}; у closing-средней — {percent(run['market']['mean_closing_average_overround'])}.

Реальный результат матча используется только после выбора ставки — для выплаты. Тест с перестановкой исходов подтверждает, что набор выбранных матчей, исходов и коэффициентов не меняется.

## 3. Кто лучше оценивает вероятности

| Источник | Accuracy | Log loss ↓ | Brier ↓ | Top-label ECE ↓ |
|---|---:|---:|---:|---:|
{probability_table(metrics)}

Даже ранний рынок имеет log loss {decimal(overall.loc['early_market', 'log_loss'], 4)}, то есть превосходит `full` ещё до финального движения линии. Closing market дополнительно улучшает accuracy до {percent(overall.loc['closing_market', 'accuracy'])} против {percent(overall.loc['full', 'accuracy'])} и Brier score до {decimal(overall.loc['closing_market', 'brier'], 4)} против {decimal(overall.loc['full', 'brier'], 4)}.

Преимущество closing market по log loss сохраняется во всех трёх лигах и всех трёх сезонах; все семь соответствующих интервалов разницы `full − market` лежат выше нуля. Это не единичная неудачная подвыборка.

## 4. Основной paper backtest

На каждый матч разрешена максимум одна ставка размером 1 условная единица. Для каждого исхода рассчитывается `edge = p_model × odds − 1`; ставка делается только при максимальном edge не ниже 5%.

| Политика | Ставок | Покрытие | Прибыль | ROI | 95% интервал ROI | Средний CLV | Макс. просадка |
|---|---:|---:|---:|---:|---:|---:|---:|
{strategy_table(strategies)}

Основная стратегия выиграла {percent(primary['hit_rate'])} ставок при среднем коэффициенте {decimal(primary['average_odds'], 2)}. Максимальная просадка составила {decimal(primary['max_drawdown'], 2)} единицы, максимальная серия поражений — {integer(primary['longest_losing_streak'])}. Ни точечный ROI, ни bootstrap не дают оснований говорить об исторической прибыльности.

Стратегия «ставить на фаворита рынка» тоже не имеет доказанной прибыли, но её ROI {percent(favorite['roi'])} намного ближе к нулю. Это полезный sanity check: фиксированная маржа создаёт умеренно отрицательное ожидание, тогда как селекция модели ухудшает его ещё сильнее.

![Накопленная прибыль](../results/market_backtest/equity_curve.png)

## 5. Порог не спасает результат

| Минимальный edge | Ставок baseline | ROI baseline | Ставок full | ROI full |
|---:|---:|---:|---:|---:|
{sensitivity_table(strategies)}

Все восемь заранее опубликованных комбинаций модели и порога дали отрицательный ROI. Порог 10% уменьшает число ставок, но не создаёт преимущество. Поэтому нельзя выбрать лучший вариант постфактум и назвать его подтверждением гипотезы.

## 6. Почему расчётный edge не реализовался

У основной стратегии средняя вероятность выбранного исхода по модели равна {percent(primary['average_model_probability'])}, средняя вероятность безубыточности по коэффициенту — {percent(primary['average_break_even_probability'])}, а средняя closing-оценка рынка — только {percent(primary['average_closing_market_probability'])}. Из этого модель объявляет средний edge {percent(primary['average_edge'])}. Фактический ROI равен {percent(primary['roi'])}; разрыв между заявленным и реализованным результатом — {percent(primary['edge_realization_gap'])}.

| Квартиль edge | Ставок | Вероятность модели | Безубыточная вероятность | Фактическая частота | Заявленный edge | ROI |
|---|---:|---:|---:|---:|---:|---:|
{edge_table(strata)}

Рост заявленного edge не даёт монотонного роста ROI. Даже верхний квартиль, где модель обещает особенно большое преимущество, остаётся отрицательным. Значит, величина `p × odds − 1` здесь в основном измеряет **расхождение модели с рынком**, а не надёжно откалиброванную ожидаемую прибыль.

Самый ясный контроль — согласие с рыночным фаворитом:

| Решение модели | Ставок | Средний edge | ROI | Средний CLV |
|---|---:|---:|---:|---:|
| Совпадает с ранним рынком | {integer(disagreement.loc[False, 'n'])} | {percent(disagreement.loc[False, 'edge'])} | {percent(disagreement.loc[False, 'roi'])} | {percent(disagreement.loc[False, 'clv'])} |
| Спорит с ранним рынком | {integer(disagreement.loc[True, 'n'])} | {percent(disagreement.loc[True, 'edge'])} | {percent(disagreement.loc[True, 'roi'])} | {percent(disagreement.loc[True, 'clv'])} |

Чем радикальнее модель расходится с рынком, тем больше выглядит её расчётный edge, но тем хуже фактический результат. Именно это отличает настоящий сигнал от самоуверенной ошибки вероятности.

## 7. Что добавил паспорт доверия

| Уровень | Ставок | ROI | 95% интервал | Средний edge | Средний CLV |
|---|---:|---:|---:|---:|---:|
{strata_table(strata, 'trust_tier')}

Зелёный фильтр уменьшил точечный убыток до {percent(green['roi'])} по сравнению с {percent(red['roi'])} у красного уровня. Но зелёный интервал [{percent(green['roi_ci95_low'])}; {percent(green['roi_ci95_high'])}] включает ноль и не подтверждает прибыльность. Это согласуется с предыдущим этапом: паспорт полезно ранжирует неопределённость, но родственные модели могут единогласно поддержать общую переоценку.

![ROI по срезам](../results/market_backtest/roi_strata.png)

## 8. Как понимать положительный CLV при отрицательном ROI

Средний CLV основной стратегии равен {percent(primary['average_clv'])}: выбранная ранняя цена в среднем была немного выше closing. Но положительный CLV встретился лишь в {percent(primary['positive_clv_share'])} ставок, медиана равна {percent(median_clv)}, а итоговый ROI уверенно отрицателен. Несколько больших движений цены способны поднять среднее; кроме того, небольшое преимущество во времени входа не исправляет сильную ошибку собственной вероятности.

CLV здесь — дополнительная диагностика, а не оправдание убытка. Он показывает, что часть выбранных расхождений рынок позднее сокращал, но не подтверждает, что модель правильно оценивает абсолютные шансы исхода.

## 9. Три матча, объясняющие механику

1. {case_description(winner)} Это полезное попадание в редкий исход и крупнейший выигрыш серии, но один коэффициент 17 не меняет отрицательную дистанцию.
2. {case_description(largest_miss)} Closing-линия сократила цену ничьей, то есть CLV был положительным, но модель завысила её абсолютную вероятность почти в четыре раза относительно раннего рынка.
3. {case_description(clv_miss)} Это предельный пример различия CLV и результата: цена выбранного исхода сильно сократилась, но ставка проиграла, а один матч ничего не доказывает ни в одну сторону.

Смысл кейсов не в том, чтобы объяснить прибыль случайными матчами. Они показывают, как одна и та же логика иногда ловит крупную сенсацию, а иногда производит красивый, но ложный edge. Решение даёт только агрегированная серия.

## 10. Научный вывод и следующий этап

Гипотеза о готовом экономическом преимуществе текущей модели отвергается. Это не означает, что весь проект неудачен: получена граница применимости. `Full` лучше `baseline` по log loss, паспорт выделяет менее рискованные прогнозы, но обе системы уступают агрегированной информации рынка. Без внешнего benchmark небольшое улучшение модели можно было ошибочно принять за практическую ценность.

Следующий содержательный вопрос — не «какую ещё модель построить», а **какую информацию модель добавляет к рынку**. Корректное продолжение должно быть отдельным протоколом: использовать нормализованную вероятность рынка как сильный baseline, прогнозировать только остаточное отклонение, калибровать решение на прошлом и проверить неизменённое правило на будущих матчах 2026/27. Текущий отрицательный результат и все пороги при этом остаются опубликованными.

## Ограничения

- Это исторический paper backtest без реальных денег, лимитов, отклонений ставки, налогов, ограничений счёта и внутридневного проскальзывания.
- Ранние котировки источника — снимок в установленное время, а не гарантированно первая доступная цена.
- Порог заморожен до расчёта коэффициентов, но сами сезоны ранее изучались при разработке моделей; независимое подтверждение возможно только на будущем периоде.
- Недельный bootstrap сохраняет зависимость матчей внутри недели, но не моделирует все связи между командами и сезонами.
- Вторичные срезы по лиге, сезону, доверию и edge описательные и не используются для выбора победившей стратегии.

## Воспроизводимость

```bash
.venv/bin/python src/import_market_odds.py
.venv/bin/python src/market_backtest.py
.venv/bin/python src/write_market_report.py
.venv/bin/python -m unittest discover -s tests
```

Протокол зафиксирован коммитом `{PROTOCOL_COMMIT_SHORT}` до расчёта результатов. `data/market_odds_manifest.json` хранит URL и SHA-256 девяти исходных CSV; `results/market_backtest/run.json` — конфигурацию, покрытие, версии среды и контрольные суммы входов и выходов. Исходные котировки используются для некоммерческого университетского исследования с указанием Football-Data.co.uk.
"""


def main() -> None:
    metrics = pd.read_csv(RESULTS / "benchmark_metrics.csv")
    comparisons = pd.read_csv(RESULTS / "benchmark_comparisons.csv")
    strategies = pd.read_csv(RESULTS / "strategy_metrics.csv")
    strata = pd.read_csv(RESULTS / "roi_strata.csv")
    bets = pd.read_csv(RESULTS / "bets.csv")
    casebook = pd.read_csv(RESULTS / "casebook.csv")
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    path = ROOT / "reports/model_vs_market.md"
    path.write_text(
        report(metrics, comparisons, strategies, strata, bets, casebook, run),
        encoding="utf-8",
    )
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
