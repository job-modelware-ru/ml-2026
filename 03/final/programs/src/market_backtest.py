"""Compare frozen match probabilities with the bookmaker market and paper returns."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from enriched_features_experiment import file_sha256
from experiment import CLASSES, ROOT


PROTOCOL_COMMIT = "8ea5b5491242bfdb087d2f48f7d99e9ee187910f"
KEYS = ["league", "season", "date", "home", "away"]
MODELS = ["baseline", "full"]
CONFIG = {
    "protocol": "1.3",
    "run_date": "2026-10-25",
    "primary_strategy": "full_value_5pct",
    "primary_edge_threshold": 0.05,
    "sensitivity_thresholds": [0.0, 0.025, 0.05, 0.10],
    "bootstrap_repeats": 5000,
    "seed": 42,
    "calibration_bins": 10,
}


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (CONFIG["seed"] + int.from_bytes(digest[:4], "big")) % (2**32)


def devig(decimal_odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove the 1X2 overround by multiplicative normalization."""
    odds = np.asarray(decimal_odds, dtype=float)
    if odds.ndim != 2 or odds.shape[1] != len(CLASSES):
        raise ValueError("Expected an n by 3 decimal-odds matrix")
    if not np.isfinite(odds).all() or (odds <= 1).any():
        raise ValueError("Decimal odds must be finite and greater than one")
    raw = 1.0 / odds
    total = raw.sum(axis=1)
    return raw / total[:, None], total - 1.0


def load_market_frame(
    predictions_path: Path = ROOT / "results/enriched_features/predictions.csv",
    odds_path: Path = ROOT / "data/market_odds.csv",
    passport_path: Path = ROOT / "results/prediction_trust/passport.csv",
) -> pd.DataFrame:
    predictions = pd.read_csv(predictions_path, parse_dates=["date"])
    predictions = predictions[predictions["model"].isin(MODELS)].copy()
    counts = predictions.groupby(KEYS)["model"].agg(["count", "nunique"])
    if len(counts) != 3198 or not (
        (counts["count"] == len(MODELS)) & (counts["nunique"] == len(MODELS))
    ).all():
        raise ValueError("Every fixture must have one baseline and one full prediction")
    wide_parts = []
    for model in MODELS:
        part = predictions[predictions["model"] == model].set_index(KEYS)
        part = part[["target", *CLASSES]].rename(
            columns={
                "target": f"{model}_target",
                **{label: f"{model}_p_{label}" for label in CLASSES},
            }
        )
        wide_parts.append(part)
    wide = wide_parts[0].join(wide_parts[1], validate="one_to_one").reset_index()
    if not np.array_equal(wide["baseline_target"], wide["full_target"]):
        raise ValueError("Frozen models disagree about the actual outcome")
    wide = wide.rename(columns={"full_target": "target"}).drop(columns="baseline_target")

    odds = pd.read_csv(odds_path, parse_dates=["date"])
    passport = pd.read_csv(passport_path, parse_dates=["date"])[
        KEYS + ["trust_tier", "full_confidence", "full_margin"]
    ]
    frame = wide.merge(odds, on=KEYS, how="inner", validate="one_to_one")
    frame = frame.merge(passport, on=KEYS, how="left", validate="one_to_one")
    if len(frame) != 3198 or frame["trust_tier"].isna().any():
        raise ValueError("Odds and trust passport must cover all 3,198 predictions")
    if not np.array_equal(frame["target"], frame["source_target"]):
        raise ValueError("Prediction and market-source outcomes disagree")

    early_odds = frame[[f"early_odds_{label}" for label in CLASSES]].to_numpy()
    closing_average = frame[
        [f"closing_avg_odds_{label}" for label in CLASSES]
    ].to_numpy()
    early_probability, early_overround = devig(early_odds)
    closing_probability, closing_overround = devig(closing_average)
    for index, label in enumerate(CLASSES):
        frame[f"early_market_p_{label}"] = early_probability[:, index]
        frame[f"closing_market_p_{label}"] = closing_probability[:, index]
    frame["early_overround"] = early_overround
    frame["closing_avg_overround"] = closing_overround
    frame["calendar_week"] = frame["date"].dt.to_period("W-SUN").astype(str)

    target_index = frame["target"].map({label: i for i, label in enumerate(CLASSES)})
    if target_index.isna().any():
        raise ValueError("Unknown actual outcome")
    target_index_array = target_index.to_numpy(dtype=int)
    one_hot = np.eye(len(CLASSES))[target_index_array]
    probability_sources = {
        **{
            model: frame[[f"{model}_p_{label}" for label in CLASSES]].to_numpy()
            for model in MODELS
        },
        "early_market": early_probability,
        "closing_market": closing_probability,
    }
    for name, probability in probability_sources.items():
        if not np.isfinite(probability).all() or (probability <= 0).any():
            raise ValueError(f"Invalid probabilities for {name}")
        if not np.allclose(probability.sum(axis=1), 1.0):
            raise ValueError(f"Probabilities do not sum to one for {name}")
        decision = np.asarray(CLASSES)[probability.argmax(axis=1)]
        true_probability = probability[np.arange(len(frame)), target_index_array]
        frame[f"{name}_decision"] = decision
        frame[f"{name}_true_probability"] = true_probability
        frame[f"{name}_log_loss"] = -np.log(true_probability)
        frame[f"{name}_brier"] = np.square(probability - one_hot).sum(axis=1)
        frame[f"{name}_correct"] = decision == frame["target"].to_numpy()

    for model in MODELS:
        model_probability = frame[
            [f"{model}_p_{label}" for label in CLASSES]
        ].to_numpy()
        edges = model_probability * early_odds - 1.0
        for index, label in enumerate(CLASSES):
            frame[f"{model}_edge_{label}"] = edges[:, index]
    return frame.sort_values(KEYS).reset_index(drop=True)


def metric_row(scope: str, value: str, model: str, group: pd.DataFrame) -> dict[str, object]:
    confidence = group[
        [f"{model}_p_{label}" for label in CLASSES]
        if model in MODELS
        else [f"{model}_p_{label}" for label in CLASSES]
    ].max(axis=1)
    correct = group[f"{model}_correct"].astype(float)
    ece = 0.0
    edges = np.linspace(0, 1, CONFIG["calibration_bins"] + 1)
    indices = np.digitize(confidence, edges[1:-1], right=True)
    for index in range(CONFIG["calibration_bins"]):
        selected = indices == index
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(confidence[selected].mean()) - float(correct[selected].mean())
            )
    return {
        "scope": scope,
        "value": value,
        "model": model,
        "n_matches": len(group),
        "accuracy": float(correct.mean()),
        "log_loss": float(group[f"{model}_log_loss"].mean()),
        "brier": float(group[f"{model}_brier"].mean()),
        "mean_top_probability": float(confidence.mean()),
        "top_label_ece": ece,
    }


def build_benchmark_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    models = ["baseline", "full", "early_market", "closing_market"]
    rows = [metric_row("overall", "all", model, frame) for model in models]
    for scope in ["league", "season"]:
        for value, group in frame.groupby(scope, sort=True):
            rows.extend(metric_row(scope, str(value), model, group) for model in models)
    return pd.DataFrame(rows)


def weekly_mean_difference_interval(
    group: pd.DataFrame, left: str, right: str, *seed_parts: object
) -> tuple[float, float, float]:
    difference = group[f"{left}_log_loss"] - group[f"{right}_log_loss"]
    weekly = pd.DataFrame(
        {"calendar_week": group["calendar_week"], "difference": difference}
    ).groupby("calendar_week")["difference"].agg(["sum", "count"])
    rng = np.random.default_rng(stable_seed("benchmark", *seed_parts))
    chosen = rng.integers(
        0,
        len(weekly),
        size=(CONFIG["bootstrap_repeats"], len(weekly)),
    )
    samples = weekly["sum"].to_numpy()[chosen].sum(axis=1) / weekly[
        "count"
    ].to_numpy()[chosen].sum(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high), float((samples < 0).mean())


def build_benchmark_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups: list[tuple[str, str, pd.DataFrame]] = [("overall", "all", frame)]
    for scope in ["league", "season"]:
        groups.extend((scope, str(value), group) for value, group in frame.groupby(scope))
    for scope, value, group in groups:
        for left in MODELS:
            low, high, probability_better = weekly_mean_difference_interval(
                group, left, "closing_market", scope, value, left
            )
            delta = float(
                (group[f"{left}_log_loss"] - group["closing_market_log_loss"]).mean()
            )
            rows.append(
                {
                    "scope": scope,
                    "value": value,
                    "comparison": f"{left}_minus_closing_market",
                    "n_matches": len(group),
                    "n_weeks": group["calendar_week"].nunique(),
                    "delta_log_loss": delta,
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_probability_model_better": probability_better,
                    "criterion_met": high < 0,
                }
            )
    return pd.DataFrame(rows)


def build_calibration(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    edges = np.linspace(0, 1, CONFIG["calibration_bins"] + 1)
    for model in ["full", "closing_market"]:
        probability = frame[[f"{model}_p_{label}" for label in CLASSES]].to_numpy()
        confidence = probability.max(axis=1)
        correct = frame[f"{model}_correct"].astype(float).to_numpy()
        bins = np.digitize(confidence, edges[1:-1], right=True)
        for index in range(CONFIG["calibration_bins"]):
            selected = bins == index
            rows.append(
                {
                    "model": model,
                    "bin": index,
                    "lower": edges[index],
                    "upper": edges[index + 1],
                    "n": int(selected.sum()),
                    "mean_probability": (
                        float(confidence[selected].mean()) if selected.any() else np.nan
                    ),
                    "observed_frequency": (
                        float(correct[selected].mean()) if selected.any() else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def longest_losing_streak(wins: pd.Series) -> int:
    maximum = current = 0
    for won in wins.astype(bool):
        if won:
            current = 0
        else:
            current += 1
            maximum = max(maximum, current)
    return maximum


def select_value_bets(
    frame: pd.DataFrame,
    model: str,
    threshold: float,
    strategy: str,
    trust_tier: str | None = None,
) -> pd.DataFrame:
    probability = frame[[f"{model}_p_{label}" for label in CLASSES]].to_numpy()
    odds = frame[[f"early_odds_{label}" for label in CLASSES]].to_numpy()
    closing = frame[[f"closing_odds_{label}" for label in CLASSES]].to_numpy()
    closing_average = frame[
        [f"closing_avg_odds_{label}" for label in CLASSES]
    ].to_numpy()
    early_market = frame[[f"early_market_p_{label}" for label in CLASSES]].to_numpy()
    closing_market = frame[
        [f"closing_market_p_{label}" for label in CLASSES]
    ].to_numpy()
    edge = probability * odds - 1.0
    chosen = edge.argmax(axis=1)
    maximum_edge = edge[np.arange(len(frame)), chosen]
    eligible = maximum_edge >= threshold
    if trust_tier is not None:
        eligible &= frame["trust_tier"].to_numpy() == trust_tier
    positions = np.flatnonzero(eligible)
    selected_index = chosen[eligible]
    bets = frame.iloc[positions][
        KEYS
        + [
            "calendar_week",
            "target",
            "source_home_goals",
            "source_away_goals",
            "trust_tier",
            "full_confidence",
            "full_margin",
            "early_market_decision",
            "closing_market_decision",
        ]
    ].copy()
    bets.insert(0, "strategy", strategy)
    bets["model"] = model
    bets["edge_threshold"] = threshold
    bets["selection"] = np.asarray(CLASSES)[selected_index]
    bets["model_probability"] = probability[positions, selected_index]
    bets["early_market_probability"] = early_market[positions, selected_index]
    bets["closing_market_probability"] = closing_market[positions, selected_index]
    bets["early_odds"] = odds[positions, selected_index]
    bets["closing_odds"] = closing[positions, selected_index]
    bets["closing_avg_odds"] = closing_average[positions, selected_index]
    bets["edge"] = maximum_edge[eligible]
    bets["win"] = bets["selection"].to_numpy() == bets["target"].to_numpy()
    bets["profit"] = np.where(bets["win"], bets["early_odds"] - 1.0, -1.0)
    bets["clv"] = bets["early_odds"] / bets["closing_odds"] - 1.0
    bets["disagrees_with_early_market"] = (
        bets["selection"] != bets["early_market_decision"]
    )
    return bets.sort_values(["date", "league", "home", "away"]).reset_index(drop=True)


def select_market_favorite(frame: pd.DataFrame) -> pd.DataFrame:
    odds = frame[[f"early_odds_{label}" for label in CLASSES]].to_numpy()
    closing = frame[[f"closing_odds_{label}" for label in CLASSES]].to_numpy()
    closing_average = frame[
        [f"closing_avg_odds_{label}" for label in CLASSES]
    ].to_numpy()
    early_market = frame[[f"early_market_p_{label}" for label in CLASSES]].to_numpy()
    closing_market = frame[
        [f"closing_market_p_{label}" for label in CLASSES]
    ].to_numpy()
    chosen = odds.argmin(axis=1)
    positions = np.arange(len(frame))
    bets = frame[
        KEYS
        + [
            "calendar_week",
            "target",
            "source_home_goals",
            "source_away_goals",
            "trust_tier",
            "full_confidence",
            "full_margin",
            "early_market_decision",
            "closing_market_decision",
        ]
    ].copy()
    bets.insert(0, "strategy", "market_favorite")
    bets["model"] = "early_market"
    bets["edge_threshold"] = np.nan
    bets["selection"] = np.asarray(CLASSES)[chosen]
    bets["model_probability"] = early_market[positions, chosen]
    bets["early_market_probability"] = early_market[positions, chosen]
    bets["closing_market_probability"] = closing_market[positions, chosen]
    bets["early_odds"] = odds[positions, chosen]
    bets["closing_odds"] = closing[positions, chosen]
    bets["closing_avg_odds"] = closing_average[positions, chosen]
    bets["edge"] = bets["model_probability"] * bets["early_odds"] - 1.0
    bets["win"] = bets["selection"].to_numpy() == bets["target"].to_numpy()
    bets["profit"] = np.where(bets["win"], bets["early_odds"] - 1.0, -1.0)
    bets["clv"] = bets["early_odds"] / bets["closing_odds"] - 1.0
    bets["disagrees_with_early_market"] = False
    return bets.sort_values(["date", "league", "home", "away"]).reset_index(drop=True)


def build_bets(frame: pd.DataFrame) -> pd.DataFrame:
    tables = []
    threshold_names = {0.0: "0pct", 0.025: "2p5pct", 0.05: "5pct", 0.10: "10pct"}
    for model in MODELS:
        for threshold in CONFIG["sensitivity_thresholds"]:
            strategy = f"{model}_value_{threshold_names[threshold]}"
            tables.append(select_value_bets(frame, model, threshold, strategy))
    tables.append(
        select_value_bets(
            frame,
            "full",
            CONFIG["primary_edge_threshold"],
            "full_value_5pct_green_only",
            trust_tier="green",
        )
    )
    tables.append(select_market_favorite(frame))
    bets = pd.concat(tables, ignore_index=True)
    bets = bets.sort_values(["strategy", "date", "league", "home", "away"])
    bets["cumulative_profit"] = bets.groupby("strategy")["profit"].cumsum()
    peaks = bets.groupby("strategy")["cumulative_profit"].cummax().clip(lower=0)
    bets["drawdown"] = peaks - bets["cumulative_profit"]
    return bets.reset_index(drop=True)


def roi_bootstrap(
    bets: pd.DataFrame, all_weeks: list[str], *seed_parts: object
) -> tuple[float, float, float]:
    weekly = (
        bets.groupby("calendar_week")["profit"]
        .agg(["sum", "count"])
        .reindex(all_weeks, fill_value=0)
    )
    identity_columns = [*KEYS, "selection", "profit"]
    identity = (
        bets[identity_columns]
        .sort_values(KEYS)
        .astype(str)
        .agg("|".join, axis=1)
        .str.cat(sep="\n")
    )
    fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    rng = np.random.default_rng(stable_seed("roi", fingerprint))
    chosen = rng.integers(
        0,
        len(weekly),
        size=(CONFIG["bootstrap_repeats"], len(weekly)),
    )
    profit = weekly["sum"].to_numpy()[chosen].sum(axis=1)
    stakes = weekly["count"].to_numpy()[chosen].sum(axis=1)
    samples = np.divide(
        profit,
        stakes,
        out=np.full_like(profit, np.nan, dtype=float),
        where=stakes > 0,
    )
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        return np.nan, np.nan, np.nan
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high), float((samples > 0).mean())


def strategy_row(
    strategy: str,
    bets: pd.DataFrame,
    total_matches: int,
    all_weeks: list[str],
    *seed_parts: object,
) -> dict[str, object]:
    low, high, probability_positive = roi_bootstrap(
        bets, all_weeks, strategy, *seed_parts
    )
    cumulative = bets["profit"].cumsum()
    peaks = cumulative.cummax().clip(lower=0)
    return {
        "strategy": strategy,
        "n_bets": len(bets),
        "coverage": len(bets) / total_matches,
        "turnover": float(len(bets)),
        "profit": float(bets["profit"].sum()),
        "roi": float(bets["profit"].mean()),
        "roi_ci95_low": low,
        "roi_ci95_high": high,
        "bootstrap_probability_roi_positive": probability_positive,
        "hit_rate": float(bets["win"].mean()),
        "average_odds": float(bets["early_odds"].mean()),
        "average_model_probability": float(bets["model_probability"].mean()),
        "average_break_even_probability": float((1.0 / bets["early_odds"]).mean()),
        "average_closing_market_probability": float(
            bets["closing_market_probability"].mean()
        ),
        "average_edge": float(bets["edge"].mean()),
        "edge_realization_gap": float(bets["profit"].mean() - bets["edge"].mean()),
        "average_clv": float(bets["clv"].mean()),
        "positive_clv_share": float((bets["clv"] > 0).mean()),
        "max_drawdown": float((peaks - cumulative).max()),
        "longest_losing_streak": longest_losing_streak(bets["win"]),
        "primary": strategy == CONFIG["primary_strategy"],
        "profitability_criterion_met": (
            strategy == CONFIG["primary_strategy"] and low > 0
        ),
    }


def build_strategy_metrics(frame: pd.DataFrame, bets: pd.DataFrame) -> pd.DataFrame:
    all_weeks = sorted(frame["calendar_week"].unique())
    rows = []
    for strategy, group in bets.groupby("strategy", sort=True):
        rows.append(
            strategy_row(strategy, group, len(frame), all_weeks, "overall")
        )
    return pd.DataFrame(rows)


def build_roi_strata(frame: pd.DataFrame, bets: pd.DataFrame) -> pd.DataFrame:
    primary = bets[bets["strategy"] == CONFIG["primary_strategy"]].copy()
    primary["edge_quartile"] = pd.qcut(
        primary["edge"], 4, labels=["Q1", "Q2", "Q3", "Q4"]
    ).astype(str)
    all_weeks = sorted(frame["calendar_week"].unique())
    rows = []
    for axis in ["league", "season", "selection", "trust_tier", "edge_quartile"]:
        for value, group in primary.groupby(axis, sort=True):
            row = strategy_row(
                CONFIG["primary_strategy"],
                group,
                len(frame),
                all_weeks,
                "stratum",
                axis,
                value,
            )
            row.update({"axis": axis, "value": value})
            rows.append(row)
    return pd.DataFrame(rows)


def build_casebook(bets: pd.DataFrame) -> pd.DataFrame:
    primary = bets[bets["strategy"] == CONFIG["primary_strategy"]].copy()
    columns = [
        "strategy",
        *KEYS,
        "target",
        "source_home_goals",
        "source_away_goals",
        "selection",
        "trust_tier",
        "model_probability",
        "early_market_probability",
        "early_odds",
        "closing_odds",
        "edge",
        "clv",
        "win",
        "profit",
        "disagrees_with_early_market",
    ]
    cases = []

    def add(group: pd.DataFrame, case_type: str, column: str, ascending: bool) -> None:
        selected = group.sort_values(
            [column, "date", "league", "home", "away"],
            ascending=[ascending, True, True, True, True],
        ).head(10)[columns].copy()
        selected.insert(0, "case_type", case_type)
        selected.insert(1, "rank", np.arange(1, len(selected) + 1))
        cases.append(selected)

    add(primary[primary["win"]], "largest_wins", "profit", False)
    add(primary[~primary["win"]], "highest_edge_losses", "edge", False)
    add(primary, "best_clv", "clv", False)
    add(primary, "worst_clv", "clv", True)
    add(
        primary[primary["disagrees_with_early_market"]],
        "model_market_disagreement",
        "edge",
        False,
    )
    return pd.concat(cases, ignore_index=True)


def plot_probability_benchmark(
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    calibration: pd.DataFrame,
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "baseline": "baseline",
        "full": "full",
        "early_market": "ранний рынок",
        "closing_market": "closing market",
    }
    colors = {
        "baseline": "#8d99ae",
        "full": "#277da1",
        "early_market": "#f4a261",
        "closing_market": "#2a9d8f",
    }
    overall = metrics[metrics["scope"] == "overall"].set_index("model")
    order = list(labels)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    axes[0].bar(
        [labels[name] for name in order],
        overall.loc[order, "log_loss"],
        color=[colors[name] for name in order],
    )
    axes[0].set_ylim(0.86, 1.02)
    axes[0].set_ylabel("log loss (меньше — лучше)")
    axes[0].set_title("Качество вероятностей")
    axes[0].tick_params(axis="x", rotation=20)

    selected = comparisons[
        (comparisons["comparison"] == "full_minus_closing_market")
        & (comparisons["scope"] == "league")
    ].sort_values("value")
    positions = np.arange(len(selected))
    axes[1].errorbar(
        selected["delta_log_loss"],
        positions,
        xerr=np.vstack(
            [
                selected["delta_log_loss"] - selected["ci95_low"],
                selected["ci95_high"] - selected["delta_log_loss"],
            ]
        ),
        fmt="o",
        color="#277da1",
        ecolor="#8d99ae",
        capsize=4,
    )
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_yticks(positions, selected["value"])
    axes[1].set_xlabel("full − closing market")
    axes[1].set_title("Разница log loss по лигам")
    axes[1].grid(axis="x", alpha=0.2)

    for model in ["full", "closing_market"]:
        selected_calibration = calibration[
            (calibration["model"] == model) & (calibration["n"] > 0)
        ]
        axes[2].plot(
            selected_calibration["mean_probability"],
            selected_calibration["observed_frequency"],
            marker="o",
            linewidth=2,
            color=colors[model],
            label=labels[model],
        )
    axes[2].plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    axes[2].set_xlim(0.30, 1.0)
    axes[2].set_ylim(0.30, 1.0)
    axes[2].set_xlabel("заявленная вероятность")
    axes[2].set_ylabel("фактическая частота")
    axes[2].set_title("Калибровка выбранного исхода")
    axes[2].legend(frameon=False)
    axes[2].grid(alpha=0.2)
    figure.suptitle("Модель против букмекерского рынка", fontsize=15)
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_equity_curve(bets: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strategies = {
        "full_value_5pct": ("full, edge ≥ 5%", "#277da1"),
        "baseline_value_5pct": ("baseline, edge ≥ 5%", "#8d99ae"),
        "full_value_5pct_green_only": ("full, только зелёные", "#2a9d8f"),
        "market_favorite": ("фаворит рынка", "#f4a261"),
    }
    figure, axis = plt.subplots(figsize=(11, 6.5))
    for strategy, (label, color) in strategies.items():
        selected = bets[bets["strategy"] == strategy]
        daily = selected.groupby("date")["profit"].sum().sort_index().cumsum()
        axis.plot(daily.index, daily, label=label, color=color, linewidth=2)
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set_xlabel("дата")
    axis.set_ylabel("накопленная прибыль, условные единицы")
    axis.set_title("Paper backtest: кривая прибыли при фиксированной ставке")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_roi_strata(strata: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = strata[strata["axis"].isin(["league", "season", "trust_tier", "edge_quartile"])].copy()
    selected["label"] = selected["axis"] + ": " + selected["value"].astype(str)
    selected = selected.reset_index(drop=True)
    positions = np.arange(len(selected))
    colors = np.where(selected["roi"] >= 0, "#2a9d8f", "#e76f51")
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.errorbar(
        selected["roi"],
        positions,
        xerr=np.vstack(
            [
                selected["roi"] - selected["roi_ci95_low"],
                selected["roi_ci95_high"] - selected["roi"],
            ]
        ),
        fmt="none",
        ecolor="#8d99ae",
        capsize=3,
    )
    axis.scatter(selected["roi"], positions, c=colors, s=45, zorder=3)
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.set_yticks(
        positions,
        [
            f"{label} (n={n})"
            for label, n in selected[["label", "n_bets"]].itertuples(index=False)
        ],
        fontsize=8,
    )
    axis.invert_yaxis()
    axis.set_xlabel("ROI основной стратегии")
    axis.set_title("Устойчивость результата по заранее заданным срезам")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(output: Path = ROOT / "results/market_backtest") -> dict[str, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    frame = load_market_frame()
    benchmark_metrics = build_benchmark_metrics(frame)
    benchmark_comparisons = build_benchmark_comparisons(frame)
    calibration = build_calibration(frame)
    bets = build_bets(frame)
    strategy_metrics = build_strategy_metrics(frame, bets)
    roi_strata = build_roi_strata(frame, bets)
    casebook = build_casebook(bets)
    frames = {
        "market_matches": frame,
        "benchmark_metrics": benchmark_metrics,
        "benchmark_comparisons": benchmark_comparisons,
        "calibration": calibration,
        "bets": bets,
        "strategy_metrics": strategy_metrics,
        "roi_strata": roi_strata,
        "casebook": casebook,
    }
    for name, table in frames.items():
        table.to_csv(output / f"{name}.csv", index=False)

    plot_probability_benchmark(
        benchmark_metrics,
        benchmark_comparisons,
        calibration,
        output / "probability_benchmark.png",
    )
    plot_equity_curve(bets, output / "equity_curve.png")
    plot_roi_strata(roi_strata, output / "roi_strata.png")

    input_names = [
        "results/enriched_features/predictions.csv",
        "results/prediction_trust/passport.csv",
        "data/market_odds.csv",
        "data/market_odds_manifest.json",
        "docs/market_protocol.md",
        "src/market_backtest.py",
    ]
    output_names = [
        *[f"{name}.csv" for name in frames],
        "probability_benchmark.png",
        "equity_curve.png",
        "roi_strata.png",
    ]
    primary = strategy_metrics[
        strategy_metrics["strategy"] == CONFIG["primary_strategy"]
    ].iloc[0]
    main_comparison = benchmark_comparisons[
        (benchmark_comparisons["scope"] == "overall")
        & (benchmark_comparisons["comparison"] == "full_minus_closing_market")
    ].iloc[0]
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": CONFIG["run_date"],
        "analysis_type": "historical_paper_backtest",
        "real_money_used": False,
        "models_retrained": False,
        "odds_used_for_model_training": False,
        "config": CONFIG,
        "coverage": {
            "prediction_matches": 3198,
            "complete_odds_matches": len(frame),
            "coverage": len(frame) / 3198,
        },
        "market": {
            "mean_early_overround": float(frame["early_overround"].mean()),
            "mean_closing_average_overround": float(
                frame["closing_avg_overround"].mean()
            ),
        },
        "primary_probability_comparison": main_comparison.to_dict(),
        "primary_strategy_result": primary.to_dict(),
        "provenance": {
            "inputs": {name: file_sha256(ROOT / name) for name in input_names},
            "outputs": {name: file_sha256(output / name) for name in output_names},
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        },
        "limitations": [
            "Historical paper backtest; no real money or execution simulation.",
            "Early Football-Data quotes are scheduled snapshots, not guaranteed first prices.",
            "Limits, rejected bets, taxes, account restrictions and intraday slippage are omitted.",
            "Thresholds were frozen before the odds calculation but evaluated on already inspected seasons.",
            "League, season, trust and edge strata are descriptive secondary analyses.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frames


def main() -> None:
    frames = run()
    benchmark = frames["benchmark_metrics"]
    print(benchmark[benchmark["scope"] == "overall"].to_string(index=False))
    strategies = frames["strategy_metrics"]
    selected = strategies[
        strategies["strategy"].isin(
            [
                "full_value_5pct",
                "baseline_value_5pct",
                "full_value_5pct_green_only",
                "market_favorite",
            ]
        )
    ]
    print(
        selected[
            [
                "strategy",
                "n_bets",
                "profit",
                "roi",
                "roi_ci95_low",
                "roi_ci95_high",
                "average_clv",
                "max_drawdown",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
