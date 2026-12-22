"""Build a retrospective atlas of disagreements between the full model and market."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from enriched_features_experiment import file_sha256
from experiment import CLASSES, ROOT


PROTOCOL_COMMIT = "114ec9a950c2b30fe7f5f75991c4374eb06d1bce"
KEYS = ["league", "season", "date", "home", "away"]
CONFIG = {
    "protocol": "1.4",
    "run_date": "2026-10-25",
    "movement_threshold": 0.01,
    "confident_threshold": 0.60,
    "bootstrap_repeats": 5000,
    "seed": 42,
}
PREOUTCOME_COLUMNS = [
    "decision_conflict",
    "decision_pair",
    "total_variation",
    "js_divergence",
    "conviction_gap",
    "closing_movement_for_full",
    "closing_movement",
    "closing_alignment",
    "favorite_odds",
    "favorite_odds_band",
    "conflict_strength_quartile",
    "primary_bet",
    "bet_conflict",
    "conflict_overlap",
]


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (CONFIG["seed"] + int.from_bytes(digest[:4], "big")) % (2**32)


def load_inputs(
    matches_path: Path = ROOT / "results/market_backtest/market_matches.csv",
    bets_path: Path = ROOT / "results/market_backtest/bets.csv",
    diagnostics_path: Path = ROOT / "results/error_atlas/match_diagnostics.csv",
) -> pd.DataFrame:
    matches = pd.read_csv(matches_path, parse_dates=["date"])
    if len(matches) != 3198 or matches.duplicated(KEYS).any():
        raise ValueError("Market frame must contain 3,198 unique fixtures")
    diagnostics = pd.read_csv(diagnostics_path, parse_dates=["date"])
    feature_columns = [
        *KEYS,
        "elo_diff",
        "xg_history_min",
        "home_promoted",
        "away_promoted",
        "home_matches_14d",
        "away_matches_14d",
        "elo_balance",
        "xg_depth",
        "promoted_team",
        "congestion",
        "season_phase",
    ]
    frame = matches.merge(
        diagnostics[feature_columns], on=KEYS, how="left", validate="one_to_one"
    )
    if frame[feature_columns[5:]].isna().all(axis=1).any():
        raise ValueError("At least one market fixture has no diagnostic features")

    bets = pd.read_csv(bets_path, parse_dates=["date"])
    bets = bets[bets["strategy"] == "full_value_5pct"].copy()
    if len(bets) != 2208 or bets.duplicated(KEYS).any():
        raise ValueError("Frozen primary policy must contain 2,208 unique bets")
    if not np.isclose(bets["profit"].sum(), -237.26):
        raise ValueError("Frozen primary-policy profit has changed")
    bet_columns = [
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
    bets = bets[bet_columns].rename(
        columns={column: f"bet_{column}" for column in bet_columns if column not in KEYS}
    )
    return frame.merge(bets, on=KEYS, how="left", validate="one_to_one")


def calculate_preoutcome_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate conflict membership and movement without consulting the result."""
    result = frame.copy()
    full = result[[f"full_p_{label}" for label in CLASSES]].to_numpy(dtype=float)
    early = result[[f"early_market_p_{label}" for label in CLASSES]].to_numpy(dtype=float)
    closing = result[
        [f"closing_market_p_{label}" for label in CLASSES]
    ].to_numpy(dtype=float)
    for name, probability in [("full", full), ("early", early), ("closing", closing)]:
        if not np.isfinite(probability).all() or (probability <= 0).any():
            raise ValueError(f"{name} probabilities must be finite and positive")
        if not np.allclose(probability.sum(axis=1), 1.0):
            raise ValueError(f"{name} probabilities do not sum to one")

    full_index = full.argmax(axis=1)
    early_index = early.argmax(axis=1)
    result["decision_conflict"] = full_index != early_index
    result["decision_pair"] = (
        np.asarray(CLASSES)[full_index] + "_vs_" + np.asarray(CLASSES)[early_index]
    )
    result["total_variation"] = 0.5 * np.abs(full - early).sum(axis=1)
    midpoint = 0.5 * (full + early)
    result["js_divergence"] = 0.5 * (
        (full * np.log(full / midpoint)).sum(axis=1)
        + (early * np.log(early / midpoint)).sum(axis=1)
    )
    row_index = np.arange(len(result))
    result["full_selected_market_probability"] = early[row_index, full_index]
    result["conviction_gap"] = (
        full[row_index, full_index] - early[row_index, full_index]
    )
    movement = closing[row_index, full_index] - early[row_index, full_index]
    result["closing_movement_for_full"] = movement
    threshold = CONFIG["movement_threshold"]
    result["closing_movement"] = np.select(
        [movement >= threshold, movement <= -threshold],
        ["toward_model", "away_from_model"],
        default="stable",
    )

    closing_decision = result["closing_market_decision"].to_numpy()
    full_decision = result["full_decision"].to_numpy()
    early_decision = result["early_market_decision"].to_numpy()
    conflict = result["decision_conflict"].to_numpy()
    result["closing_alignment"] = np.select(
        [
            ~conflict,
            conflict & (closing_decision == full_decision),
            conflict & (closing_decision == early_decision),
        ],
        ["same_after_agreement", "switched_to_model", "stayed_with_early_market"],
        default="third_decision",
    )

    early_odds = result[[f"early_odds_{label}" for label in CLASSES]].to_numpy()
    result["favorite_odds"] = early_odds.min(axis=1)
    result["favorite_odds_band"] = pd.cut(
        result["favorite_odds"],
        [1.0, 1.5, 2.0, 3.0, np.inf],
        labels=["<1.50", "1.50-1.99", "2.00-2.99", ">=3.00"],
        right=False,
    ).astype(str)

    result["conflict_strength_quartile"] = "agreement"
    conflict_positions = result["decision_conflict"]
    result.loc[conflict_positions, "conflict_strength_quartile"] = pd.qcut(
        result.loc[conflict_positions, "js_divergence"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
    ).astype(str)
    result["primary_bet"] = result["bet_selection"].notna()
    result["bet_conflict"] = result["primary_bet"] & (
        result["bet_selection"] != result["early_market_decision"]
    )
    result["conflict_overlap"] = np.select(
        [
            ~result["primary_bet"],
            result["decision_conflict"] & result["bet_conflict"],
            result["decision_conflict"] & ~result["bet_conflict"],
            ~result["decision_conflict"] & result["bet_conflict"],
        ],
        ["no_primary_bet", "both", "decision_only", "bet_only"],
        default="neither",
    )
    return result


def attach_outcomes(signals: pd.DataFrame) -> pd.DataFrame:
    result = signals.copy()
    conflict = result["decision_conflict"]
    result["conflict_resolution"] = np.select(
        [
            ~conflict,
            conflict & (result["target"] == result["full_decision"]),
            conflict & (result["target"] == result["early_market_decision"]),
        ],
        ["agreement", "model_right", "market_right"],
        default="third_outcome",
    )
    valid = {"agreement", "model_right", "market_right", "third_outcome"}
    if not set(result["conflict_resolution"]).issubset(valid):
        raise ValueError("Unknown conflict resolution")
    conflict_rows = result[result["decision_conflict"]]
    if len(conflict_rows) != (
        conflict_rows["conflict_resolution"].isin(
            ["model_right", "market_right", "third_outcome"]
        )
    ).sum():
        raise ValueError("Conflict resolution is not exhaustive")

    result["full_minus_early_log_loss"] = (
        result["full_log_loss"] - result["early_market_log_loss"]
    )
    result["full_minus_closing_log_loss"] = (
        result["full_log_loss"] - result["closing_market_log_loss"]
    )
    result["bet_resolution"] = "no_bet"
    bet = result["primary_bet"]
    result.loc[bet & ~result["bet_conflict"], "bet_resolution"] = "agreement"
    result.loc[
        bet & result["bet_conflict"] & (result["target"] == result["bet_selection"]),
        "bet_resolution",
    ] = "bet_right"
    result.loc[
        bet
        & result["bet_conflict"]
        & (result["target"] == result["early_market_decision"]),
        "bet_resolution",
    ] = "market_right"
    remaining = bet & result["bet_conflict"] & (
        result["bet_resolution"] == "no_bet"
    )
    result.loc[remaining, "bet_resolution"] = "third_outcome"

    calculated_win = result["target"] == result["bet_selection"]
    if not np.array_equal(
        calculated_win[bet].to_numpy(), result.loc[bet, "bet_win"].astype(bool).to_numpy()
    ):
        raise ValueError("Saved bet settlement disagrees with match outcomes")
    return result.sort_values(KEYS).reset_index(drop=True)


def weekly_delta_interval(
    group: pd.DataFrame, axis: str, value: object
) -> tuple[float, float]:
    weekly = group.groupby("calendar_week")["full_minus_early_log_loss"].agg(
        ["sum", "count"]
    )
    rng = np.random.default_rng(stable_seed("delta", axis, value))
    chosen = rng.integers(
        0, len(weekly), size=(CONFIG["bootstrap_repeats"], len(weekly))
    )
    samples = weekly["sum"].to_numpy()[chosen].sum(axis=1) / weekly[
        "count"
    ].to_numpy()[chosen].sum(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def conflict_metric_row(
    universe: str,
    axis: str,
    value: object,
    group: pd.DataFrame,
    total_matches: int,
    denominator: int,
) -> dict[str, object]:
    low, high = weekly_delta_interval(group, axis, value)
    resolution = group["conflict_resolution"].value_counts()
    return {
        "universe": universe,
        "axis": axis,
        "value": value,
        "n_matches": len(group),
        "n_weeks": group["calendar_week"].nunique(),
        "share_all_matches": len(group) / total_matches,
        "conflict_rate_within_axis": len(group) / denominator,
        "full_accuracy": float(group["full_correct"].mean()),
        "early_market_accuracy": float(group["early_market_correct"].mean()),
        "closing_market_accuracy": float(group["closing_market_correct"].mean()),
        "full_log_loss": float(group["full_log_loss"].mean()),
        "early_market_log_loss": float(group["early_market_log_loss"].mean()),
        "closing_market_log_loss": float(group["closing_market_log_loss"].mean()),
        "delta_log_loss_full_minus_early": float(
            group["full_minus_early_log_loss"].mean()
        ),
        "delta_ci95_low": low,
        "delta_ci95_high": high,
        "model_right_share": resolution.get("model_right", 0) / len(group),
        "market_right_share": resolution.get("market_right", 0) / len(group),
        "third_outcome_share": resolution.get("third_outcome", 0) / len(group),
        "mean_total_variation": float(group["total_variation"].mean()),
        "mean_js_divergence": float(group["js_divergence"].mean()),
        "mean_conviction_gap": float(group["conviction_gap"].mean()),
        "mean_closing_movement_for_full": float(
            group["closing_movement_for_full"].mean()
        ),
        "closing_switched_to_model_share": float(
            (group["closing_alignment"] == "switched_to_model").mean()
        ),
    }


def build_conflict_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    conflicts = frame[frame["decision_conflict"]].copy()
    rows = [
        conflict_metric_row("all", "overall", "all", frame, len(frame), len(frame)),
        conflict_metric_row(
            "conflicts", "overall", "conflict", conflicts, len(frame), len(frame)
        ),
    ]
    for state, group in frame.groupby("decision_conflict", sort=True):
        label = "conflict" if state else "agreement"
        rows.append(
            conflict_metric_row("all", "decision_state", label, group, len(frame), len(frame))
        )

    axes = [
        "league",
        "season",
        "full_decision",
        "early_market_decision",
        "decision_pair",
        "trust_tier",
        "promoted_team",
        "congestion",
        "xg_depth",
        "season_phase",
        "favorite_odds_band",
        "closing_movement",
        "conflict_strength_quartile",
    ]
    for axis in axes:
        full_counts = frame.groupby(axis, observed=True).size()
        for value, group in conflicts.groupby(axis, sort=True, observed=True):
            rows.append(
                conflict_metric_row(
                    "conflicts",
                    axis,
                    value,
                    group,
                    len(frame),
                    int(full_counts.loc[value]),
                )
            )
    return pd.DataFrame(rows)


def build_decision_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for full_decision in CLASSES:
        for market_decision in CLASSES:
            group = frame[
                (frame["full_decision"] == full_decision)
                & (frame["early_market_decision"] == market_decision)
            ]
            resolution = group["conflict_resolution"].value_counts()
            rows.append(
                {
                    "full_decision": full_decision,
                    "early_market_decision": market_decision,
                    "decision_conflict": full_decision != market_decision,
                    "n_matches": len(group),
                    "share_all_matches": len(group) / len(frame),
                    "full_accuracy": float(group["full_correct"].mean()),
                    "early_market_accuracy": float(
                        group["early_market_correct"].mean()
                    ),
                    "model_right": int(resolution.get("model_right", 0)),
                    "market_right": int(resolution.get("market_right", 0)),
                    "third_outcome": int(resolution.get("third_outcome", 0)),
                    "agreement_correct": int(
                        ((group["conflict_resolution"] == "agreement") & group["full_correct"]).sum()
                    ),
                    "closing_switched_to_model": int(
                        (group["closing_alignment"] == "switched_to_model").sum()
                    ),
                    "mean_js_divergence": float(group["js_divergence"].mean()),
                }
            )
    return pd.DataFrame(rows)


def roi_interval(
    group: pd.DataFrame, all_weeks: list[str], axis: str, value: object
) -> tuple[float, float, float]:
    weekly = (
        group.groupby("calendar_week")["bet_profit"]
        .agg(["sum", "count"])
        .reindex(all_weeks, fill_value=0)
    )
    identity = (
        group[[*KEYS, "bet_selection", "bet_profit"]]
        .sort_values(KEYS)
        .astype(str)
        .agg("|".join, axis=1)
        .str.cat(sep="\n")
    )
    fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    rng = np.random.default_rng(stable_seed("roi", fingerprint))
    chosen = rng.integers(
        0, len(weekly), size=(CONFIG["bootstrap_repeats"], len(weekly))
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


def bet_metric_row(
    axis: str,
    value: object,
    group: pd.DataFrame,
    total_matches: int,
    total_bets: int,
    all_weeks: list[str],
) -> dict[str, object]:
    low, high, probability_positive = roi_interval(group, all_weeks, axis, value)
    resolution = group["bet_resolution"].value_counts()
    return {
        "axis": axis,
        "value": value,
        "n_bets": len(group),
        "share_all_matches": len(group) / total_matches,
        "share_primary_bets": len(group) / total_bets,
        "n_weeks": group["calendar_week"].nunique(),
        "profit": float(group["bet_profit"].sum()),
        "roi": float(group["bet_profit"].mean()),
        "roi_ci95_low": low,
        "roi_ci95_high": high,
        "bootstrap_probability_roi_positive": probability_positive,
        "hit_rate": float(group["bet_win"].mean()),
        "average_odds": float(group["bet_early_odds"].mean()),
        "average_edge": float(group["bet_edge"].mean()),
        "average_clv": float(group["bet_clv"].mean()),
        "bet_right_share": resolution.get("bet_right", 0) / len(group),
        "market_right_share": resolution.get("market_right", 0) / len(group),
        "third_outcome_share": resolution.get("third_outcome", 0) / len(group),
        "mean_js_divergence": float(group["js_divergence"].mean()),
        "mean_conviction_gap": float(group["conviction_gap"].mean()),
    }


def build_bet_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    bets = frame[frame["primary_bet"]].copy()
    all_weeks = sorted(frame["calendar_week"].unique())
    rows = [
        bet_metric_row(
            "overall", "all", bets, len(frame), len(bets), all_weeks
        )
    ]
    axes = [
        "bet_conflict",
        "conflict_overlap",
        "trust_tier",
        "bet_resolution",
        "closing_movement",
        "conflict_strength_quartile",
        "league",
        "bet_selection",
    ]
    for axis in axes:
        for value, group in bets.groupby(axis, sort=True, observed=True):
            label = value
            if axis == "bet_conflict":
                label = "conflict" if value else "agreement"
            rows.append(
                bet_metric_row(axis, label, group, len(frame), len(bets), all_weeks)
            )
    return pd.DataFrame(rows)


def build_casebook(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        *KEYS,
        "source_home_goals",
        "source_away_goals",
        "target",
        "full_decision",
        "early_market_decision",
        "closing_market_decision",
        *[f"full_p_{label}" for label in CLASSES],
        *[f"early_market_p_{label}" for label in CLASSES],
        *[f"closing_market_p_{label}" for label in CLASSES],
        "trust_tier",
        "full_confidence",
        "full_margin",
        "decision_pair",
        "conflict_resolution",
        "total_variation",
        "js_divergence",
        "conviction_gap",
        "closing_movement_for_full",
        "closing_movement",
        "closing_alignment",
        "favorite_odds",
        "promoted_team",
        "congestion",
        "xg_depth",
        "season_phase",
        "primary_bet",
        "bet_selection",
        "bet_edge",
        "bet_clv",
        "bet_win",
        "bet_profit",
    ]
    conflict = frame["decision_conflict"]
    cases = []

    def add(mask: pd.Series, case_type: str, ranking: str, ascending: bool) -> None:
        selected = frame.loc[mask, columns].copy()
        selected = selected.sort_values(
            [ranking, "date", "league", "home", "away"],
            ascending=[ascending, True, True, True, True],
        ).head(10)
        selected.insert(0, "case_type", case_type)
        selected.insert(1, "rank", np.arange(1, len(selected) + 1))
        cases.append(selected)

    add(
        conflict & (frame["conflict_resolution"] == "model_right"),
        "model_right_market_wrong",
        "js_divergence",
        False,
    )
    add(
        conflict & (frame["conflict_resolution"] == "market_right"),
        "market_right_model_wrong",
        "js_divergence",
        False,
    )
    add(
        conflict & (frame["conflict_resolution"] == "third_outcome"),
        "third_outcome",
        "js_divergence",
        False,
    )
    add(
        conflict
        & (frame["closing_alignment"] == "switched_to_model")
        & (frame["conflict_resolution"] != "model_right"),
        "closing_switched_to_wrong_model",
        "closing_movement_for_full",
        False,
    )
    add(
        conflict
        & (frame["closing_movement"] == "away_from_model")
        & (frame["conflict_resolution"] == "model_right"),
        "market_moved_away_model_right",
        "closing_movement_for_full",
        True,
    )
    add(
        conflict
        & (frame["trust_tier"] == "green")
        & (frame["full_confidence"] >= CONFIG["confident_threshold"])
        & ~frame["full_correct"],
        "green_confident_model_error",
        "full_confidence",
        False,
    )
    add(
        frame["bet_conflict"] & frame["bet_win"].fillna(False),
        "largest_winning_conflict_bet",
        "bet_profit",
        False,
    )
    add(
        frame["bet_conflict"] & ~frame["bet_win"].fillna(False),
        "highest_edge_losing_conflict_bet",
        "bet_edge",
        False,
    )
    return pd.concat(cases, ignore_index=True)


def plot_overview(
    frame: pd.DataFrame, matrix: pd.DataFrame, path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    state = frame["decision_conflict"].value_counts().reindex([False, True])
    bars = axes[0, 0].bar(
        ["согласие", "конфликт"], state, color=["#2a9d8f", "#e76f51"]
    )
    axes[0, 0].bar_label(
        bars, labels=[f"{value}\n({value / len(frame):.1%})" for value in state]
    )
    axes[0, 0].set_ylim(0, float(state.max()) * 1.18)
    axes[0, 0].set_title("Как часто решения расходятся")
    axes[0, 0].set_ylabel("матчи")

    conflicts = frame[frame["decision_conflict"]]
    order = ["model_right", "market_right", "third_outcome"]
    labels = ["права модель", "прав рынок", "третий исход"]
    resolution = conflicts["conflict_resolution"].value_counts().reindex(order)
    bars = axes[0, 1].bar(
        labels, resolution, color=["#277da1", "#f4a261", "#8d99ae"]
    )
    axes[0, 1].bar_label(
        bars,
        labels=[f"{value}\n({value / len(conflicts):.1%})" for value in resolution],
    )
    axes[0, 1].set_ylim(0, float(resolution.max()) * 1.18)
    axes[0, 1].set_title("Кто разрешил конфликт")
    axes[0, 1].tick_params(axis="x", rotation=15)

    states = {
        "согласие": frame[~frame["decision_conflict"]],
        "конфликт": conflicts,
    }
    positions = np.arange(2)
    width = 0.25
    for offset, (model, label, color) in enumerate(
        [
            ("full", "full", "#277da1"),
            ("early_market", "ранний рынок", "#f4a261"),
            ("closing_market", "closing market", "#2a9d8f"),
        ]
    ):
        values = [float(group[f"{model}_correct"].mean()) for group in states.values()]
        axes[1, 0].bar(
            positions + (offset - 1) * width,
            values,
            width,
            label=label,
            color=color,
        )
    axes[1, 0].set_xticks(positions, states.keys())
    axes[1, 0].set_ylim(0.2, 0.75)
    axes[1, 0].set_ylabel("accuracy")
    axes[1, 0].set_title("Точность при согласии и конфликте")
    axes[1, 0].legend(frameon=False)

    heat = (
        matrix.pivot(
            index="full_decision", columns="early_market_decision", values="n_matches"
        )
        .reindex(index=CLASSES, columns=CLASSES)
        .fillna(0)
    )
    image = axes[1, 1].imshow(heat, cmap="Blues")
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            value = int(heat.iloc[row, column])
            axes[1, 1].text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > heat.to_numpy().max() * 0.55 else "black",
            )
    axes[1, 1].set_xticks(range(3), CLASSES)
    axes[1, 1].set_yticks(range(3), CLASSES)
    axes[1, 1].set_xlabel("решение раннего рынка")
    axes[1, 1].set_ylabel("решение full")
    axes[1, 1].set_title("Матрица решений")
    figure.colorbar(image, ax=axes[1, 1], shrink=0.8)
    figure.suptitle("Атлас конфликтов модели и рынка", fontsize=15)
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_strength(
    frame: pd.DataFrame, bet_metrics: pd.DataFrame, path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conflicts = frame[frame["decision_conflict"]]
    order = ["Q1", "Q2", "Q3", "Q4"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    positions = np.arange(4)
    bottom = np.zeros(4)
    resolution_config = [
        ("model_right", "права модель", "#277da1"),
        ("market_right", "прав рынок", "#f4a261"),
        ("third_outcome", "третий исход", "#8d99ae"),
    ]
    for resolution, label, color in resolution_config:
        values = []
        for quartile in order:
            group = conflicts[conflicts["conflict_strength_quartile"] == quartile]
            values.append(float((group["conflict_resolution"] == resolution).mean()))
        axes[0].bar(positions, values, bottom=bottom, label=label, color=color)
        bottom += np.asarray(values)
    axes[0].set_xticks(positions, order)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("доля конфликтов")
    axes[0].set_title("Кто прав при росте расхождения")
    axes[0].legend(frameon=False, fontsize=8)

    movement_order = ["toward_model", "stable", "away_from_model"]
    movement_labels = ["к модели", "стабильно", "от модели"]
    movement = pd.crosstab(
        conflicts["closing_movement"], conflicts["conflict_resolution"], normalize="index"
    ).reindex(movement_order)
    bottom = np.zeros(len(movement))
    for resolution, label, color in resolution_config:
        values = movement.get(resolution, pd.Series(0, index=movement.index)).to_numpy()
        axes[1].bar(np.arange(len(movement)), values, bottom=bottom, label=label, color=color)
        bottom += values
    axes[1].set_xticks(np.arange(len(movement)), movement_labels)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Движение closing-линии и исход")
    axes[1].tick_params(axis="x", rotation=15)

    selected = bet_metrics[
        (bet_metrics["axis"] == "conflict_strength_quartile")
        & (bet_metrics["value"].isin(order))
    ].set_index("value").reindex(order)
    axes[2].errorbar(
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
    axes[2].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[2].set_yticks(positions, [f"{q} (n={int(selected.loc[q, 'n_bets'])})" for q in order])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("ROI primary value-ставок")
    axes[2].set_title("Сила конфликта не создаёт edge")
    axes[2].grid(axis="x", alpha=0.2)
    figure.suptitle("Сила конфликта, движение рынка и экономический результат", fontsize=14)
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_strata(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_order = ["league", "trust_tier", "promoted_team", "xg_depth", "season_phase"]
    selected = metrics[
        (metrics["universe"] == "conflicts") & metrics["axis"].isin(axes_order)
    ].copy()
    selected["axis_order"] = selected["axis"].map(
        {axis: index for index, axis in enumerate(axes_order)}
    )
    selected = selected.sort_values(["axis_order", "value"]).reset_index(drop=True)
    selected["label"] = selected["axis"] + ": " + selected["value"].astype(str)
    positions = np.arange(len(selected))
    figure, axes = plt.subplots(1, 2, figsize=(14, 8.5))
    axes[0].barh(positions, selected["conflict_rate_within_axis"], color="#e76f51")
    axes[0].set_yticks(
        positions,
        [
            f"{label} (n={int(n)})"
            for label, n in selected[["label", "n_matches"]].itertuples(index=False)
        ],
        fontsize=8,
    )
    axes[0].invert_yaxis()
    axes[0].set_xlabel("доля матчей с конфликтом")
    axes[0].set_title("Где модель чаще спорит с рынком")
    axes[0].grid(axis="x", alpha=0.2)

    axes[1].errorbar(
        selected["delta_log_loss_full_minus_early"],
        positions,
        xerr=np.vstack(
            [
                selected["delta_log_loss_full_minus_early"] - selected["delta_ci95_low"],
                selected["delta_ci95_high"] - selected["delta_log_loss_full_minus_early"],
            ]
        ),
        fmt="o",
        color="#277da1",
        ecolor="#8d99ae",
        capsize=3,
    )
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_yticks(positions, [])
    axes[1].set_xlabel("full − ранний рынок: log loss")
    axes[1].set_title("Кто лучше оценивает вероятности в конфликте")
    axes[1].grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(output: Path = ROOT / "results/market_conflicts") -> dict[str, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    frame = attach_outcomes(calculate_preoutcome_signals(load_inputs()))
    metrics = build_conflict_metrics(frame)
    matrix = build_decision_matrix(frame)
    bet_metrics = build_bet_metrics(frame)
    casebook = build_casebook(frame)
    frames = {
        "match_conflicts": frame,
        "conflict_metrics": metrics,
        "decision_matrix": matrix,
        "bet_metrics": bet_metrics,
        "casebook": casebook,
    }
    for name, table in frames.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot_overview(frame, matrix, output / "overview.png")
    plot_strength(frame, bet_metrics, output / "conflict_strength.png")
    plot_strata(metrics, output / "conflict_strata.png")

    conflicts = frame[frame["decision_conflict"]]
    conflict_resolution = conflicts["conflict_resolution"].value_counts()
    primary_bets = frame[frame["primary_bet"]]
    input_names = [
        "results/market_backtest/market_matches.csv",
        "results/market_backtest/bets.csv",
        "results/error_atlas/match_diagnostics.csv",
        "results/prediction_trust/passport.csv",
        "docs/market_conflict_protocol.md",
        "src/market_conflict_atlas.py",
    ]
    output_names = [
        *[f"{name}.csv" for name in frames],
        "overview.png",
        "conflict_strength.png",
        "conflict_strata.png",
    ]
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": CONFIG["run_date"],
        "analysis_type": "retrospective_model_market_conflict_atlas",
        "models_retrained": False,
        "betting_policy_changed": False,
        "config": CONFIG,
        "n_matches": len(frame),
        "decision_conflicts": int(frame["decision_conflict"].sum()),
        "decision_conflict_rate": float(frame["decision_conflict"].mean()),
        "resolution": {
            name: int(conflict_resolution.get(name, 0))
            for name in ["model_right", "market_right", "third_outcome"]
        },
        "primary_bets": len(primary_bets),
        "primary_bet_conflicts": int(primary_bets["bet_conflict"].sum()),
        "primary_profit": float(primary_bets["bet_profit"].sum()),
        "primary_roi": float(primary_bets["bet_profit"].mean()),
        "closing_alignment_in_conflicts": {
            key: int(value)
            for key, value in conflicts["closing_alignment"].value_counts().items()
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
            "Retrospective explanatory atlas on seasons already inspected during development.",
            "Conflict strata are descriptive and not adjusted for multiple comparisons.",
            "Market movement is observational and does not identify the information causing it.",
            "No subgroup in this atlas may be promoted to a betting rule without future validation.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frames


def main() -> None:
    frames = run()
    frame = frames["match_conflicts"]
    conflicts = frame[frame["decision_conflict"]]
    print(
        f"Decision conflicts: {len(conflicts)}/{len(frame)} "
        f"({len(conflicts) / len(frame):.2%})"
    )
    print(conflicts["conflict_resolution"].value_counts().to_string())
    print(
        frames["bet_metrics"][
            frames["bet_metrics"]["axis"].isin(["overall", "bet_conflict"])
        ][
            ["axis", "value", "n_bets", "profit", "roi", "roi_ci95_low", "roi_ci95_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
