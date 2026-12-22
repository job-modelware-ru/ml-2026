"""Decompose the frozen full-model betting edge into auditable components."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from enriched_features_experiment import file_sha256
from experiment import CLASSES, ROOT


PROTOCOL_COMMIT = "fc9fe2df75ca5ff51ab20f75fbb517e2d8545895"
KEYS = ["league", "season", "date", "home", "away"]
MODELS = ["baseline", "xg", "context", "full"]
CONFIG = {
    "protocol": "1.5",
    "run_date": "2026-10-25",
    "edge_threshold": 0.05,
    "bootstrap_repeats": 5000,
    "seed": 42,
    "identity_tolerance": 1e-12,
}
PREOUTCOME_COLUMNS = [
    *[f"{model}_policy_selection" for model in MODELS],
    *[f"{model}_policy_edge" for model in MODELS],
    *[f"{model}_policy_eligible" for model in MODELS],
    "selection_lift",
    "edge_component_market_tax",
    "edge_component_baseline_divergence",
    "edge_component_xg",
    "edge_component_context",
    "edge_origin",
    "odds_band",
    "edge_band",
    "selection_lift_band",
    "clv_direction",
    "dominant_incremental_component",
]


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (CONFIG["seed"] + int.from_bytes(digest[:4], "big")) % (2**32)


def _assert_probability_matrix(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{name} probabilities must be finite and positive")
    if not np.allclose(values.sum(axis=1), 1.0):
        raise ValueError(f"{name} probabilities do not sum to one")


def load_inputs(
    predictions_path: Path = ROOT / "results/enriched_features/predictions.csv",
    matches_path: Path = ROOT / "results/market_backtest/market_matches.csv",
    bets_path: Path = ROOT / "results/market_backtest/bets.csv",
    conflicts_path: Path = ROOT / "results/market_conflicts/match_conflicts.csv",
) -> pd.DataFrame:
    predictions = pd.read_csv(predictions_path, parse_dates=["date"])
    if set(predictions["model"].unique()) != set(MODELS):
        raise ValueError("Expected baseline, xg, context and full predictions")

    model_frames: dict[str, pd.DataFrame] = {}
    expected_keys: pd.MultiIndex | None = None
    expected_targets: pd.Series | None = None
    for model in MODELS:
        part = predictions[predictions["model"] == model].copy()
        if len(part) != 3198 or part.duplicated(KEYS).any():
            raise ValueError(f"{model} must contain 3,198 unique fixtures")
        keys = pd.MultiIndex.from_frame(part[KEYS].sort_values(KEYS))
        if expected_keys is None:
            expected_keys = keys
            expected_targets = part.sort_values(KEYS)["target"].reset_index(drop=True)
        elif not keys.equals(expected_keys):
            raise ValueError(f"{model} fixture keys do not align")
        elif not part.sort_values(KEYS)["target"].reset_index(drop=True).equals(
            expected_targets
        ):
            raise ValueError(f"{model} outcomes do not align")
        model_frames[model] = part[
            [*KEYS, *CLASSES]
        ].rename(columns={label: f"{model}_p_{label}" for label in CLASSES})

    matches = pd.read_csv(matches_path, parse_dates=["date"])
    if len(matches) != 3198 or matches.duplicated(KEYS).any():
        raise ValueError("Market frame must contain 3,198 unique fixtures")
    prediction_targets = predictions[predictions["model"] == "baseline"][
        [*KEYS, "target"]
    ]
    target_check = matches.merge(
        prediction_targets,
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_prediction"),
    )
    if not (target_check["target"] == target_check["target_prediction"]).all():
        raise ValueError("Prediction and market outcomes do not align")
    frame = matches.copy()
    for model in ["xg", "context"]:
        frame = frame.merge(model_frames[model], on=KEYS, how="left", validate="one_to_one")
    for model in ["baseline", "full"]:
        aligned = frame.merge(
            model_frames[model], on=KEYS, how="left", validate="one_to_one", suffixes=("", "_saved")
        )
        for label in CLASSES:
            left = aligned[f"{model}_p_{label}"]
            right = aligned[f"{model}_p_{label}_saved"]
            if not np.allclose(left, right):
                raise ValueError(f"{model} probabilities disagree across frozen inputs")

    conflicts = pd.read_csv(conflicts_path, parse_dates=["date"])
    conflict_columns = [
        *KEYS,
        "conflict_overlap",
        "decision_conflict",
        "bet_conflict",
    ]
    frame = frame.merge(
        conflicts[conflict_columns], on=KEYS, how="left", validate="one_to_one"
    )

    frozen = pd.read_csv(bets_path, parse_dates=["date"])
    frozen = frozen[frozen["strategy"] == "full_value_5pct"].copy()
    if len(frozen) != 2208 or frozen.duplicated(KEYS).any():
        raise ValueError("Frozen primary policy must contain 2,208 unique bets")
    frozen_columns = [
        *KEYS,
        "selection",
        "model_probability",
        "early_market_probability",
        "closing_market_probability",
        "early_odds",
        "closing_odds",
        "edge",
        "clv",
        "win",
        "profit",
    ]
    frozen = frozen[frozen_columns].rename(
        columns={column: f"frozen_{column}" for column in frozen_columns if column not in KEYS}
    )
    frame = frame.merge(frozen, on=KEYS, how="left", validate="one_to_one")
    if frame[[f"xg_p_{label}" for label in CLASSES]].isna().any().any():
        raise ValueError("xG predictions did not cover all market fixtures")
    if frame[[f"context_p_{label}" for label in CLASSES]].isna().any().any():
        raise ValueError("Context predictions did not cover all market fixtures")
    return frame.sort_values(KEYS).reset_index(drop=True)


def _selected(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return values[np.arange(len(values)), indices]


def calculate_preoutcome_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate selections and attribution without consulting match outcomes."""
    result = frame.copy()
    odds = result[[f"early_odds_{label}" for label in CLASSES]].to_numpy(dtype=float)
    closing_odds = result[
        [f"closing_odds_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    early_market = result[
        [f"early_market_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    closing_market = result[
        [f"closing_market_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    if not np.isfinite(odds).all() or (odds <= 1).any():
        raise ValueError("Early odds must be finite and greater than one")
    if not np.isfinite(closing_odds).all() or (closing_odds <= 1).any():
        raise ValueError("Closing odds must be finite and greater than one")
    _assert_probability_matrix("early market", early_market)
    _assert_probability_matrix("closing market", closing_market)

    probabilities: dict[str, np.ndarray] = {}
    edges: dict[str, np.ndarray] = {}
    selections: dict[str, np.ndarray] = {}
    for model in MODELS:
        probability = result[
            [f"{model}_p_{label}" for label in CLASSES]
        ].to_numpy(dtype=float)
        _assert_probability_matrix(model, probability)
        edge = probability * odds - 1.0
        selected_index = edge.argmax(axis=1)
        maximum_edge = _selected(edge, selected_index)
        probability_selected = _selected(probability, selected_index)
        probabilities[model] = probability
        edges[model] = edge
        selections[model] = selected_index
        result[f"{model}_policy_selection"] = np.asarray(CLASSES)[selected_index]
        result[f"{model}_policy_edge"] = maximum_edge
        result[f"{model}_policy_probability"] = probability_selected
        result[f"{model}_policy_eligible"] = maximum_edge >= CONFIG["edge_threshold"]

    selected_index = selections["full"]
    result["full_policy_odds"] = _selected(odds, selected_index)
    result["full_policy_closing_odds"] = _selected(closing_odds, selected_index)
    result["full_policy_early_market_probability"] = _selected(
        early_market, selected_index
    )
    result["full_policy_closing_market_probability"] = _selected(
        closing_market, selected_index
    )
    for model in MODELS:
        result[f"{model}_probability_for_full_selection"] = _selected(
            probabilities[model], selected_index
        )

    baseline = result["baseline_probability_for_full_selection"].to_numpy()
    xg = result["xg_probability_for_full_selection"].to_numpy()
    context = result["context_probability_for_full_selection"].to_numpy()
    full = result["full_probability_for_full_selection"].to_numpy()
    selected_odds = result["full_policy_odds"].to_numpy()
    selected_market = result["full_policy_early_market_probability"].to_numpy()
    shapley_xg_probability = 0.5 * ((xg - baseline) + (full - context))
    shapley_context_probability = 0.5 * ((context - baseline) + (full - xg))
    result["shapley_xg_probability"] = shapley_xg_probability
    result["shapley_context_probability"] = shapley_context_probability
    result["edge_component_market_tax"] = selected_odds * selected_market - 1.0
    result["edge_component_baseline_divergence"] = selected_odds * (
        baseline - selected_market
    )
    result["edge_component_xg"] = selected_odds * shapley_xg_probability
    result["edge_component_context"] = selected_odds * shapley_context_probability
    result["edge_component_sum"] = result[
        [
            "edge_component_market_tax",
            "edge_component_baseline_divergence",
            "edge_component_xg",
            "edge_component_context",
        ]
    ].sum(axis=1)

    full_decision_index = probabilities["full"].argmax(axis=1)
    full_decision_edge = _selected(edges["full"], full_decision_index)
    result["full_decision_edge"] = full_decision_edge
    result["selection_lift"] = result["full_policy_edge"] - full_decision_edge

    baseline_same = result["baseline_policy_eligible"] & (
        result["baseline_policy_selection"] == result["full_policy_selection"]
    )
    xg_same = result["xg_policy_eligible"] & (
        result["xg_policy_selection"] == result["full_policy_selection"]
    )
    context_same = result["context_policy_eligible"] & (
        result["context_policy_selection"] == result["full_policy_selection"]
    )
    result["edge_origin"] = np.select(
        [
            baseline_same,
            ~baseline_same & xg_same & ~context_same,
            ~baseline_same & ~xg_same & context_same,
            ~baseline_same & xg_same & context_same,
        ],
        [
            "baseline_carried",
            "xg_only_path",
            "context_only_path",
            "both_single_paths",
        ],
        default="joint_or_switch",
    )

    result["odds_band"] = pd.cut(
        result["full_policy_odds"],
        [0, 3, 5, 8, np.inf],
        labels=["<3", "3-4.99", "5-7.99", ">=8"],
        right=False,
    ).astype(str)
    result["edge_band"] = pd.cut(
        result["full_policy_edge"],
        [0.05, 0.10, 0.25, 0.50, np.inf],
        labels=["5-9.99%", "10-24.99%", "25-49.99%", ">=50%"],
        right=False,
    ).astype(str)
    lift = result["selection_lift"].to_numpy()
    result["selection_lift_band"] = np.select(
        [lift <= CONFIG["identity_tolerance"], lift < 0.10, lift < 0.25],
        ["0", "0-10%", "10-25%"],
        default=">=25%",
    )
    result["clv"] = (
        result["full_policy_odds"] / result["full_policy_closing_odds"] - 1.0
    )
    result["clv_direction"] = np.select(
        [result["clv"] > CONFIG["identity_tolerance"], result["clv"] < -CONFIG["identity_tolerance"]],
        ["positive", "negative"],
        default="flat",
    )
    xg_component = result["edge_component_xg"].to_numpy()
    context_component = result["edge_component_context"].to_numpy()
    result["dominant_incremental_component"] = np.select(
        [
            (xg_component > 0) & (xg_component > context_component),
            (context_component > 0) & (context_component > xg_component),
        ],
        ["xg", "context"],
        default="offsetting/mixed",
    )

    probability_error = np.max(
        np.abs(
            full
            - baseline
            - shapley_xg_probability
            - shapley_context_probability
        )
    )
    edge_error = np.max(
        np.abs(result["edge_component_sum"] - result["full_policy_edge"])
    )
    if probability_error > CONFIG["identity_tolerance"]:
        raise ValueError("Shapley probabilities do not reconstruct full minus baseline")
    if edge_error > CONFIG["identity_tolerance"]:
        raise ValueError("Edge components do not reconstruct full edge")
    return result


def attach_outcomes(signals: pd.DataFrame) -> pd.DataFrame:
    result = signals.copy()
    for model in MODELS:
        selection = result[f"{model}_policy_selection"]
        eligible = result[f"{model}_policy_eligible"]
        result[f"{model}_policy_win"] = eligible & (selection == result["target"])
        result[f"{model}_policy_profit"] = np.where(
            eligible,
            np.where(
                selection == result["target"],
                result[[f"early_odds_{label}" for label in CLASSES]].to_numpy()[
                    np.arange(len(result)),
                    selections_to_indices(selection),
                ]
                - 1.0,
                -1.0,
            ),
            np.nan,
        )

    primary = result["full_policy_eligible"]
    result["win"] = result["full_policy_win"]
    result["profit"] = result["full_policy_profit"]
    result["probability_gap"] = (
        result["full_probability_for_full_selection"] - result["win"].astype(float)
    )
    result["edge_optimism"] = result["full_policy_edge"] - result["profit"]
    frozen = result["frozen_selection"].notna()
    if not np.array_equal(primary.to_numpy(), frozen.to_numpy()):
        raise ValueError("Replayed full policy membership differs from frozen bets")
    comparisons = [
        ("full_policy_selection", "frozen_selection", "selection"),
        ("full_policy_edge", "frozen_edge", "edge"),
        ("full_policy_probability", "frozen_model_probability", "probability"),
        ("full_policy_odds", "frozen_early_odds", "odds"),
        ("clv", "frozen_clv", "CLV"),
        ("profit", "frozen_profit", "profit"),
    ]
    for left, right, name in comparisons:
        if name == "selection":
            same = result.loc[primary, left].to_numpy() == result.loc[primary, right].to_numpy()
            if not same.all():
                raise ValueError(f"Replayed full policy {name} differs from frozen bets")
        elif not np.allclose(result.loc[primary, left], result.loc[primary, right]):
            raise ValueError(f"Replayed full policy {name} differs from frozen bets")
    if not np.isclose(result.loc[primary, "profit"].sum(), -237.26):
        raise ValueError("Replayed full policy profit has changed")
    return result


def selections_to_indices(selection: pd.Series) -> np.ndarray:
    mapping = {label: index for index, label in enumerate(CLASSES)}
    indices = selection.map(mapping)
    if indices.isna().any():
        raise ValueError("Unknown outcome label")
    return indices.to_numpy(dtype=int)


def _bootstrap_intervals(
    group: pd.DataFrame,
    all_weeks: list[str],
    edge_column: str,
    profit_column: str,
    selection_column: str,
) -> tuple[float, float, float, float, float]:
    weekly = group.assign(
        optimism=group[edge_column] - group[profit_column]
    ).groupby("calendar_week").agg(
        profit_sum=(profit_column, "sum"),
        optimism_sum=("optimism", "sum"),
        count=(profit_column, "count"),
    ).reindex(all_weeks, fill_value=0)
    identity = (
        group[[*KEYS, selection_column, profit_column]]
        .sort_values(KEYS)
        .astype(str)
        .agg("|".join, axis=1)
        .str.cat(sep="\n")
    )
    fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    rng = np.random.default_rng(stable_seed("edge_anatomy", fingerprint))
    chosen = rng.integers(
        0, len(weekly), size=(CONFIG["bootstrap_repeats"], len(weekly))
    )
    counts = weekly["count"].to_numpy()[chosen].sum(axis=1)
    profits = weekly["profit_sum"].to_numpy()[chosen].sum(axis=1)
    optimism = weekly["optimism_sum"].to_numpy()[chosen].sum(axis=1)
    valid = counts > 0
    roi_samples = profits[valid] / counts[valid]
    optimism_samples = optimism[valid] / counts[valid]
    roi_low, roi_high = np.quantile(roi_samples, [0.025, 0.975])
    optimism_low, optimism_high = np.quantile(optimism_samples, [0.025, 0.975])
    return (
        float(roi_low),
        float(roi_high),
        float((roi_samples > 0).mean()),
        float(optimism_low),
        float(optimism_high),
    )


def metric_row(
    universe: str,
    axis: str,
    value: object,
    group: pd.DataFrame,
    universe_size: int,
    all_weeks: list[str],
) -> dict[str, object]:
    roi_low, roi_high, roi_positive, optimism_low, optimism_high = _bootstrap_intervals(
        group,
        all_weeks,
        "full_policy_edge",
        "profit",
        "full_policy_selection",
    )
    observed = float(group["win"].mean())
    full_probability = float(group["full_probability_for_full_selection"].mean())
    edge = float(group["full_policy_edge"].mean())
    roi = float(group["profit"].mean())
    return {
        "universe": universe,
        "axis": axis,
        "value": value,
        "n_bets": len(group),
        "share_universe": len(group) / universe_size,
        "n_weeks": group["calendar_week"].nunique(),
        "average_odds": float(group["full_policy_odds"].mean()),
        "baseline_probability": float(
            group["baseline_probability_for_full_selection"].mean()
        ),
        "xg_probability": float(group["xg_probability_for_full_selection"].mean()),
        "context_probability": float(
            group["context_probability_for_full_selection"].mean()
        ),
        "full_probability": full_probability,
        "early_market_probability": float(
            group["full_policy_early_market_probability"].mean()
        ),
        "closing_market_probability": float(
            group["full_policy_closing_market_probability"].mean()
        ),
        "observed_frequency": observed,
        "full_probability_gap": full_probability - observed,
        "market_probability_gap": float(
            group["full_policy_early_market_probability"].mean()
        )
        - observed,
        "average_claimed_edge": edge,
        "profit": float(group["profit"].sum()),
        "roi": roi,
        "roi_ci95_low": roi_low,
        "roi_ci95_high": roi_high,
        "bootstrap_probability_roi_positive": roi_positive,
        "edge_optimism": edge - roi,
        "edge_optimism_ci95_low": optimism_low,
        "edge_optimism_ci95_high": optimism_high,
        "average_clv": float(group["clv"].mean()),
        "positive_clv_share": float((group["clv"] > 0).mean()),
        "average_selection_lift": float(group["selection_lift"].mean()),
        "component_market_tax": float(group["edge_component_market_tax"].mean()),
        "component_baseline_divergence": float(
            group["edge_component_baseline_divergence"].mean()
        ),
        "component_xg": float(group["edge_component_xg"].mean()),
        "component_context": float(group["edge_component_context"].mean()),
    }


def build_anatomy_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    primary = frame[frame["full_policy_eligible"]].copy()
    bet_only = primary[primary["conflict_overlap"] == "bet_only"].copy()
    all_weeks = sorted(frame["calendar_week"].unique())
    axes = [
        "conflict_overlap",
        "edge_origin",
        "full_policy_selection",
        "odds_band",
        "edge_band",
        "selection_lift_band",
        "league",
        "season",
        "trust_tier",
        "clv_direction",
        "dominant_incremental_component",
    ]
    rows: list[dict[str, object]] = []
    for universe, population in [("primary", primary), ("bet_only", bet_only)]:
        rows.append(
            metric_row(universe, "overall", "all", population, len(population), all_weeks)
        )
        for axis in axes:
            for value, group in population.groupby(axis, sort=True, observed=True):
                rows.append(
                    metric_row(
                        universe, axis, value, group, len(population), all_weeks
                    )
                )
    return pd.DataFrame(rows)


def build_counterfactual_policies(frame: pd.DataFrame) -> pd.DataFrame:
    all_weeks = sorted(frame["calendar_week"].unique())
    rows = []
    for model in MODELS:
        eligible = frame[f"{model}_policy_eligible"]
        group = frame[eligible].copy()
        edge_column = f"{model}_policy_edge"
        profit_column = f"{model}_policy_profit"
        selection_column = f"{model}_policy_selection"
        low, high, probability_positive, optimism_low, optimism_high = _bootstrap_intervals(
            group, all_weeks, edge_column, profit_column, selection_column
        )
        rows.append(
            {
                "model": model,
                "n_bets": len(group),
                "n_weeks": group["calendar_week"].nunique(),
                "profit": float(group[profit_column].sum()),
                "roi": float(group[profit_column].mean()),
                "roi_ci95_low": low,
                "roi_ci95_high": high,
                "bootstrap_probability_roi_positive": probability_positive,
                "average_claimed_edge": float(group[edge_column].mean()),
                "edge_optimism": float(
                    (group[edge_column] - group[profit_column]).mean()
                ),
                "edge_optimism_ci95_low": optimism_low,
                "edge_optimism_ci95_high": optimism_high,
                "hit_rate": float(group[f"{model}_policy_win"].mean()),
                "average_odds": float(
                    _selected(
                        group[[f"early_odds_{label}" for label in CLASSES]].to_numpy(),
                        selections_to_indices(group[selection_column]),
                    ).mean()
                ),
                "market_conflict_share": float(
                    (group[selection_column] != group["early_market_decision"]).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def build_component_summary(frame: pd.DataFrame) -> pd.DataFrame:
    primary = frame[frame["full_policy_eligible"]].copy()
    groups: list[tuple[str, pd.DataFrame]] = [("all", primary)]
    groups.extend(
        (str(value), group)
        for value, group in primary.groupby("conflict_overlap", sort=True)
    )
    groups.extend(
        (f"origin:{value}", group)
        for value, group in primary.groupby("edge_origin", sort=True)
    )
    rows = []
    for scope, group in groups:
        rows.append(
            {
                "scope": scope,
                "n_bets": len(group),
                "average_claimed_edge": float(group["full_policy_edge"].mean()),
                "component_market_tax": float(group["edge_component_market_tax"].mean()),
                "component_baseline_divergence": float(
                    group["edge_component_baseline_divergence"].mean()
                ),
                "component_xg": float(group["edge_component_xg"].mean()),
                "component_context": float(group["edge_component_context"].mean()),
                "component_sum": float(group["edge_component_sum"].mean()),
                "average_selection_lift": float(group["selection_lift"].mean()),
                "full_probability": float(
                    group["full_probability_for_full_selection"].mean()
                ),
                "observed_frequency": float(group["win"].mean()),
                "roi": float(group["profit"].mean()),
            }
        )
    return pd.DataFrame(rows)


def build_casebook(frame: pd.DataFrame) -> pd.DataFrame:
    primary = frame[frame["full_policy_eligible"]].copy()
    columns = [
        *KEYS,
        "source_home_goals",
        "source_away_goals",
        "target",
        "full_decision",
        "early_market_decision",
        "conflict_overlap",
        "edge_origin",
        "full_policy_selection",
        "full_policy_odds",
        "baseline_probability_for_full_selection",
        "xg_probability_for_full_selection",
        "context_probability_for_full_selection",
        "full_probability_for_full_selection",
        "full_policy_early_market_probability",
        "full_policy_closing_market_probability",
        "full_policy_edge",
        "selection_lift",
        "edge_component_market_tax",
        "edge_component_baseline_divergence",
        "edge_component_xg",
        "edge_component_context",
        "dominant_incremental_component",
        "clv",
        "win",
        "profit",
    ]
    cases = []

    def add(mask: pd.Series, case_type: str, ranking: str, ascending: bool) -> None:
        selected = primary.loc[mask.loc[primary.index], columns].copy()
        selected = selected.sort_values(
            [ranking, "date", "league", "home", "away"],
            ascending=[ascending, True, True, True, True],
        ).head(10)
        selected.insert(0, "case_type", case_type)
        selected.insert(1, "rank", np.arange(1, len(selected) + 1))
        cases.append(selected)

    all_rows = pd.Series(True, index=frame.index)
    add(all_rows, "largest_xg_contribution", "edge_component_xg", False)
    add(all_rows, "largest_context_contribution", "edge_component_context", False)
    add(
        all_rows,
        "largest_baseline_market_divergence",
        "edge_component_baseline_divergence",
        False,
    )
    add(all_rows, "largest_selection_lift", "selection_lift", False)
    add(~frame["full_policy_win"], "highest_edge_loss", "full_policy_edge", False)
    add(frame["full_policy_win"], "highest_edge_win", "full_policy_edge", False)
    add(~frame["full_policy_win"], "best_clv_loss", "clv", False)
    add(frame["full_policy_win"], "worst_clv_win", "clv", True)
    return pd.concat(cases, ignore_index=True)


def plot_decomposition(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["all", "neither", "bet_only", "both"]
    labels = ["все", "согласие", "bet-only", "оба конфликта"]
    selected = summary.set_index("scope").reindex(order)
    components = [
        ("component_market_tax", "ценовая маржа", "#8d99ae"),
        ("component_baseline_divergence", "baseline − рынок", "#e76f51"),
        ("component_xg", "xG", "#277da1"),
        ("component_context", "контекст", "#2a9d8f"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    positions = np.arange(len(order))
    width = 0.19
    for index, (column, label, color) in enumerate(components):
        axes[0].bar(
            positions + (index - 1.5) * width,
            selected[column],
            width,
            label=label,
            color=color,
        )
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xticks(
        positions,
        [f"{label}\n(n={int(selected.loc[key, 'n_bets'])})" for key, label in zip(order, labels)],
    )
    axes[0].set_ylabel("вклад в edge")
    axes[0].set_title("Из чего складывается заявленный edge")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].scatter(
        selected["average_claimed_edge"],
        selected["roi"],
        s=np.sqrt(selected["n_bets"]) * 18,
        color=["#264653", "#2a9d8f", "#f4a261", "#e76f51"],
    )
    minimum = min(float(selected["roi"].min()), 0)
    maximum = float(selected["average_claimed_edge"].max()) * 1.05
    axes[1].plot([minimum, maximum], [minimum, maximum], "--", color="black", linewidth=1)
    for key, label in zip(order, labels):
        axes[1].annotate(
            label,
            (selected.loc[key, "average_claimed_edge"], selected.loc[key, "roi"]),
            xytext=(5, 5),
            textcoords="offset points",
        )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("средний заявленный edge")
    axes[1].set_ylabel("фактический ROI")
    axes[1].set_title("Ожидание модели и результат")
    axes[1].grid(alpha=0.2)
    figure.suptitle("Анатомия edge основной политики", fontsize=15)
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_calibration(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["<3", "3-4.99", "5-7.99", ">=8"]
    selected = metrics[
        (metrics["universe"] == "primary") & (metrics["axis"] == "odds_band")
    ].set_index("value").reindex(order)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    positions = np.arange(len(order))
    width = 0.25
    for offset, (column, label, color) in enumerate(
        [
            ("full_probability", "full", "#277da1"),
            ("early_market_probability", "рынок", "#f4a261"),
            ("observed_frequency", "факт", "#2a9d8f"),
        ]
    ):
        axes[0].bar(
            positions + (offset - 1) * width,
            selected[column],
            width,
            label=label,
            color=color,
        )
    axes[0].set_xticks(
        positions,
        [f"{band}\n(n={int(selected.loc[band, 'n_bets'])})" for band in order],
    )
    axes[0].set_ylabel("вероятность / частота")
    axes[0].set_title("Калибровка выбранного исхода по коэффициенту")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)

    edge_order = ["5-9.99%", "10-24.99%", "25-49.99%", ">=50%"]
    edge = metrics[
        (metrics["universe"] == "primary") & (metrics["axis"] == "edge_band")
    ].set_index("value").reindex(edge_order)
    axes[1].errorbar(
        edge["average_claimed_edge"],
        edge["roi"],
        yerr=np.vstack([edge["roi"] - edge["roi_ci95_low"], edge["roi_ci95_high"] - edge["roi"]]),
        fmt="o",
        color="#e76f51",
        ecolor="#8d99ae",
        capsize=4,
    )
    for band in edge_order:
        axes[1].annotate(
            f"{band}, n={int(edge.loc[band, 'n_bets'])}",
            (edge.loc[band, "average_claimed_edge"], edge.loc[band, "roi"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    low = min(float(edge["roi_ci95_low"].min()), 0)
    high = float(edge["average_claimed_edge"].max()) * 1.05
    axes[1].plot([low, high], [low, high], "--", color="black", linewidth=1)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("средний заявленный edge")
    axes[1].set_ylabel("фактический ROI")
    axes[1].set_title("Рост edge не реализуется в доходность")
    axes[1].grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_paths(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [
        "baseline_carried",
        "xg_only_path",
        "context_only_path",
        "both_single_paths",
        "joint_or_switch",
    ]
    labels = ["baseline", "только xG", "только контекст", "оба пути", "совместно/смена"]
    selected = metrics[
        (metrics["universe"] == "primary") & (metrics["axis"] == "edge_origin")
    ].set_index("value").reindex(order)
    positions = np.arange(len(order))
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    bars = axes[0].bar(positions, selected["n_bets"], color="#277da1")
    axes[0].bar_label(bars)
    axes[0].set_xticks(positions, labels, rotation=20, ha="right")
    axes[0].set_ylabel("ставки")
    axes[0].set_title("Как возник выбор full")
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].errorbar(
        selected["roi"],
        positions,
        xerr=np.vstack(
            [
                selected["roi"] - selected["roi_ci95_low"],
                selected["roi_ci95_high"] - selected["roi"],
            ]
        ),
        fmt="o",
        color="#e76f51",
        ecolor="#8d99ae",
        capsize=4,
    )
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_yticks(
        positions,
        [f"{label} (n={int(selected.loc[key, 'n_bets'])})" for key, label in zip(order, labels)],
    )
    axes[1].invert_yaxis()
    axes[1].set_xlabel("ROI")
    axes[1].set_title("Доходность путей решения")
    axes[1].grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(output: Path = ROOT / "results/false_edge_anatomy") -> dict[str, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    frame = attach_outcomes(calculate_preoutcome_signals(load_inputs()))
    primary = frame[frame["full_policy_eligible"]].copy().reset_index(drop=True)
    metrics = build_anatomy_metrics(frame)
    policies = build_counterfactual_policies(frame)
    components = build_component_summary(frame)
    casebook = build_casebook(frame)
    frames = {
        "bet_anatomy": primary,
        "anatomy_metrics": metrics,
        "counterfactual_policies": policies,
        "component_summary": components,
        "casebook": casebook,
    }
    for name, table in frames.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot_decomposition(components, output / "edge_decomposition.png")
    plot_calibration(metrics, output / "calibration_vs_roi.png")
    plot_paths(metrics, output / "decision_paths.png")

    bet_only = primary[primary["conflict_overlap"] == "bet_only"]
    input_names = [
        "results/enriched_features/predictions.csv",
        "results/market_backtest/market_matches.csv",
        "results/market_backtest/bets.csv",
        "results/market_conflicts/match_conflicts.csv",
        "docs/false_edge_anatomy_protocol.md",
        "src/false_edge_anatomy.py",
    ]
    output_names = [
        *[f"{name}.csv" for name in frames],
        "edge_decomposition.png",
        "calibration_vs_roi.png",
        "decision_paths.png",
    ]
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": CONFIG["run_date"],
        "analysis_type": "retrospective_false_edge_anatomy",
        "models_retrained": False,
        "probabilities_recalibrated": False,
        "betting_policy_changed": False,
        "config": CONFIG,
        "n_matches": len(frame),
        "primary_bets": len(primary),
        "primary_profit": float(primary["profit"].sum()),
        "primary_roi": float(primary["profit"].mean()),
        "bet_only_bets": len(bet_only),
        "mean_claimed_edge": float(primary["full_policy_edge"].mean()),
        "mean_edge_optimism": float(primary["edge_optimism"].mean()),
        "maximum_probability_identity_error": float(
            np.max(
                np.abs(
                    primary["full_probability_for_full_selection"]
                    - primary["baseline_probability_for_full_selection"]
                    - primary["shapley_xg_probability"]
                    - primary["shapley_context_probability"]
                )
            )
        ),
        "maximum_edge_identity_error": float(
            np.max(
                np.abs(primary["edge_component_sum"] - primary["full_policy_edge"])
            )
        ),
        "edge_origin_counts": {
            str(key): int(value) for key, value in primary["edge_origin"].value_counts().items()
        },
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
            "Retrospective diagnostic on matches already used in earlier development.",
            "Feature-block attribution describes model-output changes, not causal football effects.",
            "Counterfactual policies are explanatory and were not prespecified as trading strategies.",
            "No subgroup may be promoted to a betting rule without prospective validation.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frames


def main() -> None:
    frames = run()
    print(frames["counterfactual_policies"].to_string(index=False))
    print("\nComponent summary")
    print(frames["component_summary"].head(4).to_string(index=False))


if __name__ == "__main__":
    main()
