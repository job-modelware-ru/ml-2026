"""Use the early betting market as the baseline and let models only correct it."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from enriched_features_experiment import file_sha256
from experiment import CLASSES, ROOT


PROTOCOL_COMMIT = "a225f622fdf3895464b7d21054299b896f5d3019"
KEYS = ["league", "season", "date", "home", "away"]
MODELS = ["baseline", "xg", "context", "full"]
SEASONS = ["2022-2023", "2023-2024", "2024-2025"]
FOLDS = [
    {
        "fold": "2022-23_to_2023-24",
        "train_seasons": ["2022-2023"],
        "evaluation_season": "2023-2024",
    },
    {
        "fold": "2022-24_to_2024-25",
        "train_seasons": ["2022-2023", "2023-2024"],
        "evaluation_season": "2024-2025",
    },
]
CONFIG = {
    "protocol": "1.6",
    "run_date": "2026-10-25",
    "primary_candidate": "market_plus_full",
    "alpha_min": 0.0,
    "alpha_max": 1.0,
    "alpha_step": 0.01,
    "edge_threshold": 0.05,
    "bootstrap_repeats": 5000,
    "seed": 42,
    "calibration_bins": 10,
}


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (CONFIG["seed"] + int.from_bytes(digest[:4], "big")) % (2**32)


def _assert_probability_matrix(name: str, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(CLASSES):
        raise ValueError(f"{name} must be an n by 3 probability matrix")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{name} probabilities must be finite and positive")
    if not np.allclose(values.sum(axis=1), 1.0):
        raise ValueError(f"{name} probabilities do not sum to one")


def log_pool(
    market_probability: np.ndarray,
    model_probability: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Interpolate market and model probabilities in log-probability space."""
    market = np.asarray(market_probability, dtype=float)
    model = np.asarray(model_probability, dtype=float)
    _assert_probability_matrix("market", market)
    _assert_probability_matrix("model", model)
    if market.shape != model.shape:
        raise ValueError("Market and model matrices must have the same shape")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between zero and one")
    if alpha == 0.0:
        return market.copy()
    if alpha == 1.0:
        return model.copy()
    log_probability = (1.0 - alpha) * np.log(market) + alpha * np.log(model)
    log_probability -= log_probability.max(axis=1, keepdims=True)
    probability = np.exp(log_probability)
    probability /= probability.sum(axis=1, keepdims=True)
    _assert_probability_matrix("hybrid", probability)
    return probability


def _target_index(target: pd.Series) -> np.ndarray:
    indices = target.map({label: index for index, label in enumerate(CLASSES)})
    if indices.isna().any():
        raise ValueError("Unknown match target")
    return indices.to_numpy(dtype=int)


def _losses(probability: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return -np.log(probability[np.arange(len(probability)), targets])


def load_inputs(
    predictions_path: Path = ROOT / "results/enriched_features/predictions.csv",
    market_path: Path = ROOT / "results/market_backtest/market_matches.csv",
) -> pd.DataFrame:
    """Align the four frozen model forecasts with early and closing market data."""
    predictions = pd.read_csv(predictions_path, parse_dates=["date"])
    market = pd.read_csv(market_path, parse_dates=["date"])
    if set(predictions["model"].unique()) != set(MODELS):
        raise ValueError("Expected baseline, xg, context and full predictions")
    if len(market) != 3198 or market.duplicated(KEYS).any():
        raise ValueError("Expected 3,198 unique market fixtures")
    if set(market["season"].unique()) != set(SEASONS):
        raise ValueError("Unexpected market seasons")

    frame = market.copy()
    for model in MODELS:
        part = predictions[predictions["model"] == model].copy()
        if len(part) != 3198 or part.duplicated(KEYS).any():
            raise ValueError(f"{model} must contain 3,198 unique fixtures")
        part = part[[*KEYS, "target", *CLASSES]].rename(
            columns={
                "target": f"{model}_saved_target",
                **{label: f"{model}_saved_p_{label}" for label in CLASSES},
            }
        )
        frame = frame.merge(part, on=KEYS, how="left", validate="one_to_one")
        if frame[f"{model}_saved_target"].isna().any():
            raise ValueError(f"{model} predictions do not cover all market fixtures")
        if not (frame["target"] == frame[f"{model}_saved_target"]).all():
            raise ValueError(f"{model} and market targets do not align")
        for label in CLASSES:
            saved = frame[f"{model}_saved_p_{label}"].to_numpy(dtype=float)
            existing_name = f"{model}_p_{label}"
            if existing_name in frame:
                if not np.allclose(frame[existing_name].to_numpy(dtype=float), saved):
                    raise ValueError(f"Frozen {model} probabilities disagree")
            else:
                frame[existing_name] = saved
        frame = frame.drop(
            columns=[
                f"{model}_saved_target",
                *[f"{model}_saved_p_{label}" for label in CLASSES],
            ]
        )

    probability_sources = {
        **{
            model: frame[[f"{model}_p_{label}" for label in CLASSES]].to_numpy()
            for model in MODELS
        },
        "early_market": frame[
            [f"early_market_p_{label}" for label in CLASSES]
        ].to_numpy(),
        "closing_market": frame[
            [f"closing_market_p_{label}" for label in CLASSES]
        ].to_numpy(),
    }
    for name, probability in probability_sources.items():
        _assert_probability_matrix(name, probability)
    early_odds = frame[[f"early_odds_{label}" for label in CLASSES]].to_numpy()
    if not np.isfinite(early_odds).all() or (early_odds <= 1).any():
        raise ValueError("Early decimal odds must be finite and greater than one")
    frame["calendar_week"] = frame["date"].dt.to_period("W-SUN").astype(str)
    return frame.sort_values(KEYS).reset_index(drop=True)


def tune_alpha(
    market_probability: np.ndarray,
    model_probability: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """Choose the smallest alpha attaining minimum log loss on the fixed grid."""
    alphas = np.round(
        np.arange(
            CONFIG["alpha_min"],
            CONFIG["alpha_max"] + CONFIG["alpha_step"] / 2,
            CONFIG["alpha_step"],
        ),
        2,
    )
    rows = []
    for alpha in alphas:
        probability = log_pool(market_probability, model_probability, float(alpha))
        rows.append(
            {
                "alpha": float(alpha),
                "log_loss": float(_losses(probability, targets).mean()),
            }
        )
    curve = pd.DataFrame(rows)
    selected_position = int(curve["log_loss"].to_numpy().argmin())
    selected_alpha = float(curve.iloc[selected_position]["alpha"])
    curve["selected"] = curve["alpha"] == selected_alpha
    return selected_alpha, curve


def _attach_probability_metrics(
    table: pd.DataFrame, prefix: str, probability: np.ndarray
) -> None:
    targets = _target_index(table["target"])
    one_hot = np.eye(len(CLASSES))[targets]
    decisions = np.asarray(CLASSES)[probability.argmax(axis=1)]
    for index, label in enumerate(CLASSES):
        table[f"{prefix}_p_{label}"] = probability[:, index]
    table[f"{prefix}_decision"] = decisions
    table[f"{prefix}_true_probability"] = probability[
        np.arange(len(table)), targets
    ]
    table[f"{prefix}_log_loss"] = _losses(probability, targets)
    table[f"{prefix}_brier"] = np.square(probability - one_hot).sum(axis=1)
    table[f"{prefix}_correct"] = decisions == table["target"].to_numpy()


def fit_market_anchors(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tune on past seasons and emit strictly held-forward hybrid predictions."""
    market_all = frame[
        [f"early_market_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    targets_all = _target_index(frame["target"])
    tuning_tables: list[pd.DataFrame] = []
    weight_rows: list[dict[str, object]] = []
    prediction_tables: list[pd.DataFrame] = []
    base_columns = [
        *KEYS,
        "calendar_week",
        "target",
        "source_home_goals",
        "source_away_goals",
        *[f"early_odds_{label}" for label in CLASSES],
        *[f"closing_odds_{label}" for label in CLASSES],
        *[f"closing_avg_odds_{label}" for label in CLASSES],
    ]

    for fold in FOLDS:
        train_mask = frame["season"].isin(fold["train_seasons"]).to_numpy()
        evaluation_mask = (
            frame["season"] == fold["evaluation_season"]
        ).to_numpy()
        if train_mask.sum() != 1066 * len(fold["train_seasons"]):
            raise ValueError("Unexpected meta-training sample size")
        if evaluation_mask.sum() != 1066:
            raise ValueError("Unexpected held-forward sample size")

        for model in MODELS:
            model_all = frame[
                [f"{model}_p_{label}" for label in CLASSES]
            ].to_numpy(dtype=float)
            selected_alpha, curve = tune_alpha(
                market_all[train_mask],
                model_all[train_mask],
                targets_all[train_mask],
            )
            curve.insert(0, "base_model", model)
            curve.insert(0, "candidate", f"market_plus_{model}")
            curve.insert(0, "evaluation_season", fold["evaluation_season"])
            curve.insert(0, "train_seasons", "+".join(fold["train_seasons"]))
            curve.insert(0, "fold", fold["fold"])
            tuning_tables.append(curve)

            train_market_loss = float(
                _losses(market_all[train_mask], targets_all[train_mask]).mean()
            )
            train_model_loss = float(
                _losses(model_all[train_mask], targets_all[train_mask]).mean()
            )
            weight_rows.append(
                {
                    "fold": fold["fold"],
                    "train_seasons": "+".join(fold["train_seasons"]),
                    "evaluation_season": fold["evaluation_season"],
                    "candidate": f"market_plus_{model}",
                    "base_model": model,
                    "n_train": int(train_mask.sum()),
                    "n_evaluation": int(evaluation_mask.sum()),
                    "alpha": selected_alpha,
                    "market_share": 1.0 - selected_alpha,
                    "model_share": selected_alpha,
                    "train_market_log_loss": train_market_loss,
                    "train_selected_log_loss": float(
                        curve.loc[curve["selected"], "log_loss"].iloc[0]
                    ),
                    "train_raw_model_log_loss": train_model_loss,
                    "train_raw_model_minus_market": train_model_loss
                    - train_market_loss,
                }
            )

            selected = frame.loc[evaluation_mask, base_columns].copy()
            selected.insert(len(KEYS), "fold", fold["fold"])
            selected.insert(len(KEYS) + 1, "candidate", f"market_plus_{model}")
            selected.insert(len(KEYS) + 2, "base_model", model)
            selected.insert(len(KEYS) + 3, "alpha", selected_alpha)
            market = market_all[evaluation_mask]
            raw_model = model_all[evaluation_mask]
            closing = frame.loc[
                evaluation_mask,
                [f"closing_market_p_{label}" for label in CLASSES],
            ].to_numpy(dtype=float)
            hybrid = log_pool(market, raw_model, selected_alpha)
            _attach_probability_metrics(selected, "market", market)
            _attach_probability_metrics(selected, "model", raw_model)
            _attach_probability_metrics(selected, "hybrid", hybrid)
            _attach_probability_metrics(selected, "closing", closing)
            selected["hybrid_minus_market_log_loss"] = (
                selected["hybrid_log_loss"] - selected["market_log_loss"]
            )
            selected["model_minus_market_log_loss"] = (
                selected["model_log_loss"] - selected["market_log_loss"]
            )
            selected["hybrid_improves_market"] = (
                selected["hybrid_log_loss"] < selected["market_log_loss"]
            )
            prediction_tables.append(selected)

    tuning = pd.concat(tuning_tables, ignore_index=True)
    weights = pd.DataFrame(weight_rows)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    predictions = predictions.sort_values(
        ["candidate", "date", "league", "home", "away"]
    ).reset_index(drop=True)
    if len(predictions) != 2132 * len(MODELS):
        raise ValueError("Expected 2,132 held-forward forecasts per candidate")
    return weights, tuning, predictions


def _top_label_ece(probability: np.ndarray, target: pd.Series) -> float:
    confidence = probability.max(axis=1)
    decision = probability.argmax(axis=1)
    correct = decision == _target_index(target)
    edges = np.linspace(0, 1, CONFIG["calibration_bins"] + 1)
    bins = np.digitize(confidence, edges[1:-1], right=True)
    ece = 0.0
    for index in range(CONFIG["calibration_bins"]):
        selected = bins == index
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(confidence[selected].mean()) - float(correct[selected].mean())
            )
    return ece


def metric_row(
    scope: str,
    value: str,
    system: str,
    group: pd.DataFrame,
    prefix: str,
) -> dict[str, object]:
    probability = group[
        [f"{prefix}_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    targets = _target_index(group["target"])
    one_hot = np.eye(len(CLASSES))[targets]
    decisions = probability.argmax(axis=1)
    true_probability = probability[np.arange(len(group)), targets]
    return {
        "scope": scope,
        "value": value,
        "system": system,
        "n_matches": len(group),
        "accuracy": float((decisions == targets).mean()),
        "log_loss": float((-np.log(true_probability)).mean()),
        "brier": float(np.square(probability - one_hot).sum(axis=1).mean()),
        "mean_top_probability": float(probability.max(axis=1).mean()),
        "top_label_ece": _top_label_ece(probability, group["target"]),
        "mean_alpha": (
            float(group["alpha"].mean()) if prefix == "hybrid" else np.nan
        ),
    }


def _metric_groups(frame: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    groups: list[tuple[str, str, pd.DataFrame]] = [("overall", "all", frame)]
    for scope in ["season", "league"]:
        groups.extend(
            (scope, str(value), group)
            for value, group in frame.groupby(scope, sort=True)
        )
    return groups


def build_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    reference = predictions[
        predictions["candidate"] == CONFIG["primary_candidate"]
    ]
    for scope, value, group in _metric_groups(reference):
        rows.append(metric_row(scope, value, "early_market", group, "market"))
        rows.append(metric_row(scope, value, "closing_market", group, "closing"))
    for model in MODELS:
        candidate = f"market_plus_{model}"
        selected = predictions[predictions["candidate"] == candidate]
        for scope, value, group in _metric_groups(selected):
            rows.append(metric_row(scope, value, f"raw_{model}", group, "model"))
            rows.append(metric_row(scope, value, candidate, group, "hybrid"))
    return pd.DataFrame(rows)


def weekly_delta_interval(
    group: pd.DataFrame, delta_column: str, *seed_parts: object
) -> tuple[float, float, float]:
    weekly = group.groupby("calendar_week")[delta_column].agg(["sum", "count"])
    rng = np.random.default_rng(stable_seed("paired_delta", *seed_parts))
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


def build_comparisons(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for candidate, selected in predictions.groupby("candidate", sort=True):
        base_model = str(selected["base_model"].iloc[0])
        for scope, value, group in _metric_groups(selected):
            systems = [
                (candidate, "anchored", "hybrid_log_loss"),
                (f"raw_{base_model}", "unshrunk_counterfactual", "model_log_loss"),
            ]
            for system, comparison_kind, system_column in systems:
                for benchmark, benchmark_column in [
                    ("early_market", "market_log_loss"),
                    ("closing_market", "closing_log_loss"),
                ]:
                    delta_column = f"_delta_to_{benchmark}"
                    working = group.copy()
                    working[delta_column] = (
                        working[system_column] - working[benchmark_column]
                    )
                    low, high, probability_better = weekly_delta_interval(
                        working,
                        delta_column,
                        system,
                        benchmark,
                        scope,
                        value,
                    )
                    delta = float(working[delta_column].mean())
                    primary = (
                        system == CONFIG["primary_candidate"]
                        and benchmark == "early_market"
                        and scope == "overall"
                    )
                    rows.append(
                        {
                            "scope": scope,
                            "value": value,
                            "candidate": system,
                            "comparison_kind": comparison_kind,
                            "benchmark": benchmark,
                            "comparison": f"{system}_minus_{benchmark}",
                            "n_matches": len(group),
                            "n_weeks": group["calendar_week"].nunique(),
                            "delta_log_loss": delta,
                            "ci95_low": low,
                            "ci95_high": high,
                            "bootstrap_probability_system_better": probability_better,
                            "system_improvement_share": float(
                                (working[delta_column] < 0).mean()
                            ),
                            "primary": primary,
                            "criterion_met": bool(primary and high < 0),
                        }
                    )
    return pd.DataFrame(rows)


def build_calibration(predictions: pd.DataFrame) -> pd.DataFrame:
    reference = predictions[
        predictions["candidate"] == CONFIG["primary_candidate"]
    ].copy()
    edges = np.linspace(0, 1, CONFIG["calibration_bins"] + 1)
    rows = []
    for system, prefix in [
        ("early_market", "market"),
        ("market_plus_full", "hybrid"),
        ("raw_full", "model"),
        ("closing_market", "closing"),
    ]:
        probability = reference[
            [f"{prefix}_p_{label}" for label in CLASSES]
        ].to_numpy(dtype=float)
        confidence = probability.max(axis=1)
        correct = probability.argmax(axis=1) == _target_index(reference["target"])
        bins = np.digitize(confidence, edges[1:-1], right=True)
        for index in range(CONFIG["calibration_bins"]):
            selected = bins == index
            rows.append(
                {
                    "system": system,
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


BET_COLUMNS = [
    "strategy",
    *KEYS,
    "calendar_week",
    "target",
    "selection",
    "model_probability",
    "early_market_probability",
    "closing_market_probability",
    "early_odds",
    "closing_odds",
    "edge",
    "win",
    "profit",
    "clv",
]


def select_value_bets(
    reference: pd.DataFrame, prefix: str, strategy: str
) -> pd.DataFrame:
    probability = reference[
        [f"{prefix}_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    market = reference[
        [f"market_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    closing_market = reference[
        [f"closing_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    odds = reference[[f"early_odds_{label}" for label in CLASSES]].to_numpy()
    closing_odds = reference[
        [f"closing_odds_{label}" for label in CLASSES]
    ].to_numpy()
    edge = probability * odds - 1.0
    choices = edge.argmax(axis=1)
    maximum = edge[np.arange(len(reference)), choices]
    positions = np.flatnonzero(maximum >= CONFIG["edge_threshold"])
    if not len(positions):
        return pd.DataFrame(columns=BET_COLUMNS)
    chosen = choices[positions]
    bets = reference.iloc[positions][[*KEYS, "calendar_week", "target"]].copy()
    bets.insert(0, "strategy", strategy)
    bets["selection"] = np.asarray(CLASSES)[chosen]
    bets["model_probability"] = probability[positions, chosen]
    bets["early_market_probability"] = market[positions, chosen]
    bets["closing_market_probability"] = closing_market[positions, chosen]
    bets["early_odds"] = odds[positions, chosen]
    bets["closing_odds"] = closing_odds[positions, chosen]
    bets["edge"] = maximum[positions]
    bets["win"] = bets["selection"].to_numpy() == bets["target"].to_numpy()
    bets["profit"] = np.where(bets["win"], bets["early_odds"] - 1.0, -1.0)
    bets["clv"] = bets["early_odds"] / bets["closing_odds"] - 1.0
    return bets[BET_COLUMNS].sort_values(KEYS).reset_index(drop=True)


def _roi_interval(
    bets: pd.DataFrame, all_weeks: list[str], strategy: str
) -> tuple[float, float, float]:
    if bets.empty:
        return np.nan, np.nan, np.nan
    weekly = (
        bets.groupby("calendar_week")["profit"]
        .agg(["sum", "count"])
        .reindex(all_weeks, fill_value=0)
    )
    rng = np.random.default_rng(stable_seed("roi", strategy))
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
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high), float((samples > 0).mean())


def build_betting_diagnostic(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = predictions[
        predictions["candidate"] == CONFIG["primary_candidate"]
    ].copy()
    tables = [
        select_value_bets(reference, "market", "early_market_value_5pct"),
        select_value_bets(reference, "hybrid", "market_plus_full_value_5pct"),
    ]
    bets = pd.concat(tables, ignore_index=True)[BET_COLUMNS]
    all_weeks = sorted(reference["calendar_week"].unique())
    rows = []
    for strategy, table in zip(
        ["early_market_value_5pct", "market_plus_full_value_5pct"], tables
    ):
        low, high, probability_positive = _roi_interval(
            table, all_weeks, strategy
        )
        rows.append(
            {
                "strategy": strategy,
                "n_matches": len(reference),
                "n_bets": len(table),
                "coverage": len(table) / len(reference),
                "profit": float(table["profit"].sum()) if len(table) else 0.0,
                "roi": float(table["profit"].mean()) if len(table) else np.nan,
                "roi_ci95_low": low,
                "roi_ci95_high": high,
                "bootstrap_probability_roi_positive": probability_positive,
                "hit_rate": float(table["win"].mean()) if len(table) else np.nan,
                "average_edge": float(table["edge"].mean()) if len(table) else np.nan,
                "average_clv": float(table["clv"].mean()) if len(table) else np.nan,
                "positive_clv_share": (
                    float((table["clv"] > 0).mean()) if len(table) else np.nan
                ),
                "criterion_met": bool(len(table) and low > 0),
            }
        )
    return bets, pd.DataFrame(rows)


def build_casebook(predictions: pd.DataFrame) -> pd.DataFrame:
    """Show where an unshrunk full correction would have helped or hurt."""
    full = predictions[
        predictions["candidate"] == CONFIG["primary_candidate"]
    ].copy()
    columns = [
        *KEYS,
        "target",
        "source_home_goals",
        "source_away_goals",
        "market_decision",
        "model_decision",
        "market_true_probability",
        "model_true_probability",
        "market_log_loss",
        "model_log_loss",
        "model_minus_market_log_loss",
    ]
    cases = []
    for case_type, ascending in [
        ("counterfactual_full_helps", True),
        ("counterfactual_full_hurts", False),
    ]:
        selected = full.sort_values(
            ["model_minus_market_log_loss", "date", "league", "home", "away"],
            ascending=[ascending, True, True, True, True],
        ).head(12)[columns].copy()
        selected.insert(0, "case_type", case_type)
        selected.insert(1, "rank", np.arange(1, len(selected) + 1))
        selected.insert(2, "counterfactual_alpha", 1.0)
        cases.append(selected)
    return pd.concat(cases, ignore_index=True)


def plot_weights(weights: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"baseline": "baseline", "xg": "xG", "context": "контекст", "full": "full"}
    folds = [fold["fold"] for fold in FOLDS]
    selected = weights.copy()
    selected["fold_order"] = selected["fold"].map({fold: index for index, fold in enumerate(folds)})
    selected["model_order"] = selected["base_model"].map({model: index for index, model in enumerate(MODELS)})
    selected = selected.sort_values(["fold_order", "model_order"]).reset_index(drop=True)
    selected["label"] = selected.apply(
        lambda row: (
            ("2023/24" if row["evaluation_season"] == "2023-2024" else "2024/25")
            + " · "
            + labels[row["base_model"]]
        ),
        axis=1,
    )
    positions = np.arange(len(selected))
    figure, axis = plt.subplots(figsize=(10, 6.5))
    axis.barh(positions, selected["market_share"], color="#f4a261", label="ранний рынок")
    axis.barh(
        positions,
        selected["model_share"],
        left=selected["market_share"],
        color="#277da1",
        label="модель",
    )
    for position, market_share, model_share in zip(
        positions, selected["market_share"], selected["model_share"]
    ):
        axis.text(0.5, position, f"рынок {market_share:.0%}", ha="center", va="center", fontsize=9)
        axis.text(1.01, position, f"модель {model_share:.0%}", ha="left", va="center", fontsize=9, color="#277da1")
    axis.set_yticks(positions, selected["label"])
    axis.invert_yaxis()
    axis.set_xlim(0, 1.12)
    axis.set_xlabel("доля итогового прогноза")
    axis.set_title("Как прошлые сезоны разделили вес рынка и модели")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(frameon=False, ncol=2, loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_benchmark(
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    tuning: pd.DataFrame,
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall = metrics[metrics["scope"] == "overall"].set_index("system")
    systems = ["early_market", "market_plus_full", "raw_full", "closing_market"]
    labels = ["ранний рынок", "рынок + full", "full", "closing market"]
    colors = ["#f4a261", "#277da1", "#8d99ae", "#2a9d8f"]
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    axes[0].bar(labels, overall.loc[systems, "log_loss"], color=colors)
    bottom = min(overall.loc[systems, "log_loss"].min() - 0.01, 0.90)
    axes[0].set_ylim(bottom, overall.loc[systems, "log_loss"].max() + 0.01)
    axes[0].set_ylabel("log loss (меньше — лучше)")
    axes[0].set_title("Вневыборочное качество")
    axes[0].tick_params(axis="x", rotation=20)

    selected = comparisons[
        (comparisons["benchmark"] == "early_market")
        & (comparisons["scope"] == "overall")
        & (comparisons["comparison_kind"] == "anchored")
    ].sort_values("candidate")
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
    axes[1].set_yticks(positions, selected["candidate"].str.replace("market_plus_", "", regex=False))
    axes[1].set_xlabel("гибрид − ранний рынок")
    axes[1].set_title("Разница log loss")
    axes[1].grid(axis="x", alpha=0.2)

    full_tuning = tuning[tuning["base_model"] == "full"]
    for fold, group in full_tuning.groupby("fold", sort=False):
        label = "на 2022/23" if fold == FOLDS[0]["fold"] else "на 2022/23–2023/24"
        axes[2].plot(group["alpha"], group["log_loss"], linewidth=2, label=label)
    axes[2].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[2].set_xlabel("доля full, alpha")
    axes[2].set_ylabel("log loss на прошлом")
    axes[2].set_title("Цена отхода от рынка")
    axes[2].grid(alpha=0.2)
    axes[2].legend(frameon=False)
    figure.suptitle("Рынок как бейзлайн", fontsize=15)
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_calibration(calibration: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "early_market": ("ранний рынок", "#f4a261", "o", "-"),
        "market_plus_full": ("рынок + full", "#277da1", "x", "--"),
        "raw_full": ("full", "#8d99ae", "s", "-"),
        "closing_market": ("closing market", "#2a9d8f", "^", "-"),
    }
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    for system, (label, color, marker, linestyle) in styles.items():
        selected = calibration[(calibration["system"] == system) & (calibration["n"] > 0)]
        axis.plot(
            selected["mean_probability"],
            selected["observed_frequency"],
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=2,
        )
    axis.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1)
    axis.set_xlim(0.3, 1.0)
    axis.set_ylim(0.3, 1.0)
    axis.set_xlabel("заявленная вероятность выбранного исхода")
    axis.set_ylabel("фактическая частота")
    axis.set_title("Калибровка на будущих сезонах")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_betting_diagnostic(predictions: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference = predictions[
        predictions["candidate"] == CONFIG["primary_candidate"]
    ]
    odds = reference[[f"early_odds_{label}" for label in CLASSES]].to_numpy()
    market = reference[[f"market_p_{label}" for label in CLASSES]].to_numpy()
    hybrid = reference[[f"hybrid_p_{label}" for label in CLASSES]].to_numpy()
    maximum_market = (market * odds - 1).max(axis=1)
    maximum_hybrid = (hybrid * odds - 1).max(axis=1)
    figure, axis = plt.subplots(figsize=(9, 5.8))
    bins = np.linspace(
        min(maximum_market.min(), maximum_hybrid.min()) - 0.005,
        CONFIG["edge_threshold"] + 0.01,
        35,
    )
    axis.hist(maximum_market, bins=bins, alpha=0.55, color="#f4a261", label="ранний рынок")
    axis.hist(maximum_hybrid, bins=bins, histtype="step", linewidth=2.5, color="#277da1", label="рынок + full")
    axis.axvline(CONFIG["edge_threshold"], color="#e76f51", linestyle="--", linewidth=2, label="порог 5%")
    axis.set_xlabel("максимальный расчётный edge в матче")
    axis.set_ylabel("матчей")
    axis.set_title("Рыночно-якорная система не создаёт искусственного value")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(output: Path = ROOT / "results/market_anchor") -> dict[str, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    frame = load_inputs()
    weights, tuning, predictions = fit_market_anchors(frame)
    metrics = build_metrics(predictions)
    comparisons = build_comparisons(predictions)
    calibration = build_calibration(predictions)
    bets, strategy_metrics = build_betting_diagnostic(predictions)
    casebook = build_casebook(predictions)
    frames = {
        "weights": weights,
        "tuning": tuning,
        "predictions": predictions,
        "metrics": metrics,
        "comparisons": comparisons,
        "calibration": calibration,
        "bets": bets,
        "strategy_metrics": strategy_metrics,
        "casebook": casebook,
    }
    for name, table in frames.items():
        table.to_csv(output / f"{name}.csv", index=False)

    plot_weights(weights, output / "weights.png")
    plot_benchmark(metrics, comparisons, tuning, output / "benchmark.png")
    plot_calibration(calibration, output / "calibration.png")
    plot_betting_diagnostic(predictions, output / "betting_diagnostic.png")

    input_names = [
        "results/enriched_features/predictions.csv",
        "results/market_backtest/market_matches.csv",
        "docs/market_anchor_protocol.md",
        "src/market_anchor.py",
    ]
    output_names = [
        *[f"{name}.csv" for name in frames],
        "weights.png",
        "benchmark.png",
        "calibration.png",
        "betting_diagnostic.png",
    ]
    primary = comparisons[comparisons["primary"]].iloc[0]
    primary_strategy = strategy_metrics[
        strategy_metrics["strategy"] == "market_plus_full_value_5pct"
    ].iloc[0]
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": CONFIG["run_date"],
        "analysis_type": "retrospective_temporal_market_anchor",
        "models_retrained": False,
        "closing_market_used_for_tuning": False,
        "future_outcomes_used_for_fold_weight": False,
        "betting_policy_changed": False,
        "config": CONFIG,
        "coverage": {
            "all_matches": len(frame),
            "meta_training_only_matches": 1066,
            "primary_evaluation_matches": 2132,
            "candidates": len(MODELS),
            "prediction_rows": len(predictions),
        },
        "selected_weights": weights.to_dict(orient="records"),
        "primary_probability_result": primary.to_dict(),
        "primary_betting_result": primary_strategy.to_dict(),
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
            "Previously inspected historical seasons make this a retrospective test.",
            "The weekly bootstrap holds the past-fitted alpha values fixed.",
            "Football-Data opening quotes are scheduled snapshots, not executable exchange prices.",
            "A zero selected weight does not prove that no football feature can ever add information to the market.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return frames


def main() -> None:
    frames = run()
    primary = frames["comparisons"][frames["comparisons"]["primary"]].iloc[0]
    print(
        json.dumps(
            {
                "evaluation_matches": 2132,
                "selected_alphas": sorted(frames["weights"]["alpha"].unique()),
                "primary_delta_log_loss": primary["delta_log_loss"],
                "primary_ci95": [primary["ci95_low"], primary["ci95_high"]],
                "criterion_met": bool(primary["criterion_met"]),
                "primary_bets": int(
                    frames["strategy_metrics"].set_index("strategy").loc[
                        "market_plus_full_value_5pct", "n_bets"
                    ]
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
