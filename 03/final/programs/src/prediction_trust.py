"""Build a pre-match trust passport from four frozen probability models."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from enriched_features_experiment import file_sha256, load_enriched
from experiment import CLASSES, ROOT


PROTOCOL_COMMIT = "e29fd4ee326a2d7cac5bb0509ff82c1a1b85a0e3"
FIXTURE_KEYS = ["league", "season", "date", "home", "away"]
MODELS = ["baseline", "xg", "context", "full"]
CASE_TYPES = [
    "red_caught_error",
    "red_false_alarm",
    "green_failure",
    "confident_error_flagged",
    "confident_error_missed",
]
CONFIG = {
    "protocol": "1.2",
    "run_date": "2026-10-25",
    "models": MODELS,
    "green_margin": 0.20,
    "red_margin": 0.10,
    "red_max_full_votes": 2,
    "confident_error_threshold": 0.60,
    "coverages": [round(value / 10, 1) for value in range(10, 0, -1)],
    "bootstrap_repeats": 2000,
    "seed": 42,
}


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (CONFIG["seed"] + int.from_bytes(digest[:4], "big")) % (2**32)


def load_predictions(
    path: Path = ROOT / "results/enriched_features/predictions.csv",
) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    required = set(FIXTURE_KEYS + ["target", "model", "decision", *CLASSES])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")
    frame = frame[frame["model"].isin(MODELS)].copy()
    counts = frame.groupby(FIXTURE_KEYS, dropna=False)["model"].agg(["count", "nunique"])
    if not ((counts["count"] == len(MODELS)) & (counts["nunique"] == len(MODELS))).all():
        raise ValueError("Every fixture must have exactly four frozen model predictions")
    if (frame.groupby(FIXTURE_KEYS)["target"].nunique() != 1).any():
        raise ValueError("Models disagree about the actual outcome label")
    probability = frame[CLASSES].to_numpy(dtype=float)
    if not np.isfinite(probability).all() or (probability <= 0).any():
        raise ValueError("Probabilities must be finite and positive")
    if not np.allclose(probability.sum(axis=1), 1.0):
        raise ValueError("Probabilities do not sum to one")
    calculated = np.asarray(CLASSES)[probability.argmax(axis=1)]
    if not np.array_equal(calculated, frame["decision"].to_numpy()):
        raise ValueError("Stored decisions do not match probability argmax")
    return frame.sort_values(FIXTURE_KEYS + ["model"]).reset_index(drop=True)


def calculate_trust_signals(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate signals and tiers without consulting the actual outcome."""
    metadata_columns = [
        "target",
        "xg_history_min",
        "home_promoted",
        "away_promoted",
        "home_matches_14d",
        "away_matches_14d",
    ]
    available_metadata = [column for column in metadata_columns if column in predictions.columns]
    metadata = (
        predictions.groupby(FIXTURE_KEYS, as_index=False, sort=True)[available_metadata]
        .first()
        .sort_values(FIXTURE_KEYS)
        .reset_index(drop=True)
    )
    model_frames = []
    for model in MODELS:
        part = predictions[predictions["model"] == model].set_index(FIXTURE_KEYS)
        part = part[["decision", *CLASSES]].rename(
            columns={
                "decision": f"{model}_decision",
                **{label: f"{model}_p_{label}" for label in CLASSES},
            }
        )
        model_frames.append(part)
    wide = model_frames[0]
    for part in model_frames[1:]:
        wide = wide.join(part, how="inner", validate="one_to_one")
    frame = metadata.merge(wide.reset_index(), on=FIXTURE_KEYS, validate="one_to_one")

    tensor = np.stack(
        [frame[[f"{model}_p_{label}" for label in CLASSES]].to_numpy() for model in MODELS],
        axis=1,
    )
    full_probability = tensor[:, MODELS.index("full"), :]
    sorted_probability = np.sort(full_probability, axis=1)
    frame["full_confidence"] = sorted_probability[:, -1]
    frame["full_margin"] = sorted_probability[:, -1] - sorted_probability[:, -2]
    frame["full_normalized_entropy"] = (
        -(full_probability * np.log(full_probability)).sum(axis=1) / np.log(len(CLASSES))
    )

    decision_array = frame[[f"{model}_decision" for model in MODELS]].to_numpy()
    full_decision = frame["full_decision"].to_numpy()
    frame["full_agreement_votes"] = (decision_array == full_decision[:, None]).sum(axis=1)
    vote_counts = np.stack(
        [(decision_array == label).sum(axis=1) for label in CLASSES], axis=1
    )
    frame["max_consensus_votes"] = vote_counts.max(axis=1)
    frame["n_unique_decisions"] = (vote_counts > 0).sum(axis=1)

    mean_probability = tensor.mean(axis=1)
    divergence = (
        tensor * np.log(tensor / mean_probability[:, None, :])
    ).sum(axis=2).mean(axis=1)
    frame["ensemble_jsd"] = divergence
    full_index = full_probability.argmax(axis=1)
    chosen_probability = np.take_along_axis(
        tensor, np.repeat(full_index[:, None, None], len(MODELS), axis=1), axis=2
    ).squeeze(axis=2)
    frame["chosen_probability_range"] = chosen_probability.max(axis=1) - chosen_probability.min(axis=1)

    red = (
        (frame["full_margin"] < CONFIG["red_margin"])
        | (frame["full_agreement_votes"] <= CONFIG["red_max_full_votes"])
    )
    green = (
        ~red
        & (frame["full_agreement_votes"] == len(MODELS))
        & (frame["full_margin"] >= CONFIG["green_margin"])
    )
    frame["trust_tier"] = np.select([red, green], ["red", "green"], default="yellow")

    reasons = []
    for row in frame.itertuples(index=False):
        values = []
        if row.full_margin < CONFIG["red_margin"]:
            values.append("small_margin")
        if row.full_agreement_votes <= CONFIG["red_max_full_votes"]:
            values.append("split_decision")
        if not values and row.full_agreement_votes == len(MODELS) and row.full_margin >= CONFIG["green_margin"]:
            values.append("unanimous_large_margin")
        if not values and row.full_agreement_votes == len(MODELS):
            values.append("unanimous_moderate_margin")
        if not values:
            values.append("majority_support")
        reasons.append(";".join(values))
    frame["trust_reason"] = reasons

    order = frame.sort_values(
        [
            "full_agreement_votes",
            "full_margin",
            "full_confidence",
            "ensemble_jsd",
            "date",
            "league",
            "home",
            "away",
        ],
        ascending=[False, False, False, True, True, True, True, True],
    ).index
    ranks = pd.Series(np.arange(1, len(frame) + 1), index=order)
    frame["trust_rank"] = ranks.reindex(frame.index).to_numpy()
    frame["risk_percentile"] = (frame["trust_rank"] - 1) / (len(frame) - 1)
    frame["calendar_week"] = frame["date"].dt.to_period("W-SUN").astype(str)
    if {"home_promoted", "away_promoted"}.issubset(frame.columns):
        frame["promoted_team"] = np.where(
            (frame["home_promoted"] == 1) | (frame["away_promoted"] == 1),
            "at_least_one",
            "none",
        )
    if {"home_matches_14d", "away_matches_14d"}.issubset(frame.columns):
        frame["congestion"] = np.where(
            (frame["home_matches_14d"] >= 2) | (frame["away_matches_14d"] >= 2),
            "at_least_two",
            "zero_or_one",
        )
    return frame.sort_values(FIXTURE_KEYS).reset_index(drop=True)


def attach_outcomes(signals: pd.DataFrame) -> pd.DataFrame:
    frame = signals.copy()
    enriched = load_enriched()[
        FIXTURE_KEYS + ["target", "home_goals", "away_goals", "home_xg", "away_xg"]
    ].rename(columns={"target": "enriched_target"})
    frame = frame.merge(enriched, on=FIXTURE_KEYS, how="left", validate="one_to_one")
    if frame["home_goals"].isna().any():
        raise ValueError("At least one passport fixture has no score row")
    if not np.array_equal(frame["target"], frame["enriched_target"]):
        raise ValueError("Stored prediction outcomes do not match enriched match data")
    frame = frame.drop(columns="enriched_target")
    target_index = frame["target"].map({label: i for i, label in enumerate(CLASSES)}).to_numpy()
    one_hot = np.eye(len(CLASSES))[target_index]
    for model in ["baseline", "full"]:
        probability = frame[[f"{model}_p_{label}" for label in CLASSES]].to_numpy()
        true_probability = probability[np.arange(len(frame)), target_index]
        frame[f"{model}_true_probability"] = true_probability
        frame[f"{model}_log_loss"] = -np.log(true_probability)
        frame[f"{model}_brier"] = np.square(probability - one_hot).sum(axis=1)
        frame[f"{model}_correct"] = frame[f"{model}_decision"] == frame["target"]
    frame["full_error"] = ~frame["full_correct"]
    frame["full_confident_error"] = (
        frame["full_error"]
        & (frame["full_confidence"] >= CONFIG["confident_error_threshold"])
    )
    return frame


def bootstrap_accuracy(group: pd.DataFrame, *seed_parts: object) -> tuple[float, float]:
    weekly = group.groupby("calendar_week")["full_correct"].agg(["sum", "count"])
    rng = np.random.default_rng(stable_seed(*seed_parts))
    chosen = rng.integers(0, len(weekly), size=(CONFIG["bootstrap_repeats"], len(weekly)))
    samples = weekly["sum"].to_numpy()[chosen].sum(axis=1) / weekly["count"].to_numpy()[chosen].sum(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def performance_row(
    group: pd.DataFrame,
    total_matches: int,
    total_errors: int,
    *seed_parts: object,
) -> dict[str, object]:
    low, high = bootstrap_accuracy(group, *seed_parts)
    errors = int(group["full_error"].sum())
    return {
        "n_matches": len(group),
        "coverage": len(group) / total_matches,
        "n_weeks": group["calendar_week"].nunique(),
        "full_accuracy": float(group["full_correct"].mean()),
        "accuracy_ci95_low": low,
        "accuracy_ci95_high": high,
        "full_error_rate": float(group["full_error"].mean()),
        "full_log_loss": float(group["full_log_loss"].mean()),
        "full_brier": float(group["full_brier"].mean()),
        "baseline_accuracy": float(group["baseline_correct"].mean()),
        "actual_draw_share": float((group["target"] == "D").mean()),
        "predicted_draw_share": float((group["full_decision"] == "D").mean()),
        "n_errors": errors,
        "captured_error_share": errors / total_errors,
        "n_confident_errors": int(group["full_confident_error"].sum()),
    }


def build_tier_metrics(passport: pd.DataFrame) -> pd.DataFrame:
    total_errors = int(passport["full_error"].sum())
    rows = []
    for tier in ["green", "yellow", "red"]:
        group = passport[passport["trust_tier"] == tier]
        rows.append(
            {
                "trust_tier": tier,
                **performance_row(group, len(passport), total_errors, "tier", tier),
                "mean_confidence": float(group["full_confidence"].mean()),
                "mean_margin": float(group["full_margin"].mean()),
                "mean_jsd": float(group["ensemble_jsd"].mean()),
                "promoted_match_share": float((group["promoted_team"] == "at_least_one").mean()),
            }
        )
    rows.append(
        {
            "trust_tier": "overall",
            **performance_row(passport, len(passport), total_errors, "tier", "overall"),
            "mean_confidence": float(passport["full_confidence"].mean()),
            "mean_margin": float(passport["full_margin"].mean()),
            "mean_jsd": float(passport["ensemble_jsd"].mean()),
            "promoted_match_share": float((passport["promoted_team"] == "at_least_one").mean()),
        }
    )
    return pd.DataFrame(rows)


def sorted_strategy(passport: pd.DataFrame, strategy: str) -> pd.DataFrame:
    stable = ["date", "league", "home", "away"]
    if strategy == "consensus_margin":
        columns = ["full_agreement_votes", "full_margin", "full_confidence", "ensemble_jsd", *stable]
        ascending = [False, False, False, True, True, True, True, True]
    elif strategy == "confidence":
        columns = ["full_confidence", *stable]
        ascending = [False, True, True, True, True]
    elif strategy == "margin":
        columns = ["full_margin", *stable]
        ascending = [False, True, True, True, True]
    elif strategy == "low_jsd":
        columns = ["ensemble_jsd", *stable]
        ascending = [True, True, True, True, True]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return passport.sort_values(columns, ascending=ascending).reset_index(drop=True)


def build_coverage_risk(passport: pd.DataFrame) -> pd.DataFrame:
    total_errors = int(passport["full_error"].sum())
    overall_accuracy = float(passport["full_correct"].mean())
    rows = []
    for strategy in ["consensus_margin", "confidence", "margin", "low_jsd"]:
        ordered = sorted_strategy(passport, strategy)
        for requested in CONFIG["coverages"]:
            retained_n = max(1, int(np.ceil(len(passport) * requested)))
            retained = ordered.iloc[:retained_n]
            rejected = ordered.iloc[retained_n:]
            row = performance_row(
                retained,
                len(passport),
                total_errors,
                "coverage",
                strategy,
                requested,
            )
            rows.append(
                {
                    "strategy": strategy,
                    "requested_coverage": requested,
                    **row,
                    "accuracy_gain_vs_all": row["full_accuracy"] - overall_accuracy,
                    "rejected_matches": len(rejected),
                    "rejected_error_share": (
                        float(rejected["full_error"].sum() / total_errors) if len(rejected) else 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_warning_metrics(passport: pd.DataFrame) -> pd.DataFrame:
    error = passport["full_error"].astype(int).to_numpy()
    signals = {
        "one_minus_confidence": 1 - passport["full_confidence"].to_numpy(),
        "one_minus_margin": 1 - passport["full_margin"].to_numpy(),
        "normalized_entropy": passport["full_normalized_entropy"].to_numpy(),
        "decision_disagreement": 1 - passport["full_agreement_votes"].to_numpy() / len(MODELS),
        "ensemble_jsd": passport["ensemble_jsd"].to_numpy(),
        "chosen_probability_range": passport["chosen_probability_range"].to_numpy(),
        "passport_risk_percentile": passport["risk_percentile"].to_numpy(),
        "red_warning": (passport["trust_tier"] == "red").astype(float).to_numpy(),
    }
    prevalence = float(error.mean())
    rows = []
    for name, risk in signals.items():
        top_n = int(np.ceil(0.10 * len(passport)))
        top_positions = np.argsort(-risk, kind="stable")[:top_n]
        top_error_rate = float(error[top_positions].mean())
        rows.append(
            {
                "signal": name,
                "direction": "higher_is_riskier",
                "roc_auc_error": float(roc_auc_score(error, risk)),
                "average_precision_error": float(average_precision_score(error, risk)),
                "top_10pct_error_rate": top_error_rate,
                "top_10pct_lift": top_error_rate / prevalence,
                "overall_error_rate": prevalence,
            }
        )
    return pd.DataFrame(rows)


def build_casebook(passport: pd.DataFrame) -> pd.DataFrame:
    columns = [
        *FIXTURE_KEYS,
        "home_goals",
        "away_goals",
        "target",
        *[f"{model}_decision" for model in MODELS],
        *[f"{model}_p_{label}" for model in MODELS for label in CLASSES],
        "trust_tier",
        "trust_reason",
        "full_confidence",
        "full_margin",
        "full_normalized_entropy",
        "full_agreement_votes",
        "ensemble_jsd",
        "chosen_probability_range",
        "trust_rank",
        "risk_percentile",
        "full_correct",
        "full_log_loss",
        "promoted_team",
        "congestion",
    ]
    cases = []

    def add(mask: pd.Series, case_type: str, ranking_column: str, ascending: bool) -> None:
        selected = passport.loc[mask, columns].copy()
        selected.insert(0, "case_type", case_type)
        selected = selected.sort_values(
            [ranking_column, "date", "league", "home", "away"],
            ascending=[ascending, True, True, True, True],
        )
        selected["rank"] = np.arange(1, len(selected) + 1)
        selected["selected_for_report"] = selected["rank"] <= 10
        cases.append(selected)

    red = passport["trust_tier"] == "red"
    green = passport["trust_tier"] == "green"
    confident = passport["full_confidence"] >= CONFIG["confident_error_threshold"]
    add(red & passport["full_error"], "red_caught_error", "risk_percentile", False)
    add(red & passport["full_correct"], "red_false_alarm", "risk_percentile", False)
    add(green & passport["full_error"], "green_failure", "full_confidence", False)
    add(red & passport["full_error"] & confident, "confident_error_flagged", "risk_percentile", False)
    add(green & passport["full_error"] & confident, "confident_error_missed", "full_confidence", False)
    return pd.concat(cases, ignore_index=True)


def plot_overview(passport: pd.DataFrame, tiers: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = tiers.set_index("trust_tier").loc[["green", "yellow", "red"]]
    labels = ["зелёный", "жёлтый", "красный"]
    colors = ["#2a9d8f", "#e9c46a", "#e76f51"]
    positions = np.arange(3)
    overall_accuracy = float(tiers[tiers["trust_tier"] == "overall"]["full_accuracy"].iloc[0])

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    bars = axes[0, 0].bar(labels, selected["n_matches"], color=colors)
    axes[0, 0].bar_label(bars, labels=[f"{int(value)}\n({coverage:.0%})" for value, coverage in zip(selected["n_matches"], selected["coverage"])])
    axes[0, 0].set_title("Сколько матчей получает каждый уровень")
    axes[0, 0].set_ylabel("матчи")
    axes[0, 0].set_ylim(0, 2300)

    lower = selected["full_accuracy"] - selected["accuracy_ci95_low"]
    upper = selected["accuracy_ci95_high"] - selected["full_accuracy"]
    axes[0, 1].bar(positions, selected["full_accuracy"], color=colors)
    axes[0, 1].errorbar(
        positions,
        selected["full_accuracy"],
        yerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    axes[0, 1].axhline(overall_accuracy, color="#264653", linestyle="--", label=f"все матчи: {overall_accuracy:.1%}")
    axes[0, 1].set_xticks(positions, labels)
    axes[0, 1].set_ylim(0.25, 0.85)
    axes[0, 1].set_ylabel("accuracy full")
    axes[0, 1].set_title("Фактическая точность после выдачи паспорта")
    axes[0, 1].legend(frameon=False)

    width = 0.36
    axes[1, 0].bar(
        positions - width / 2,
        selected["coverage"],
        width,
        label="доля матчей",
        color="#8ecae6",
    )
    axes[1, 0].bar(
        positions + width / 2,
        selected["captured_error_share"],
        width,
        label="доля всех ошибок",
        color="#d62828",
    )
    axes[1, 0].set_xticks(positions, labels)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_title("Концентрация ошибок относительно размера уровня")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].bar(
        positions - width / 2,
        selected["actual_draw_share"],
        width,
        label="ничьи",
        color="#577590",
    )
    axes[1, 1].bar(
        positions + width / 2,
        selected["promoted_match_share"],
        width,
        label="матчи новичков",
        color="#f9844a",
    )
    axes[1, 1].set_xticks(positions, labels)
    axes[1, 1].set_ylim(0, 0.55)
    axes[1, 1].set_title("Состав уровней доверия")
    axes[1, 1].legend(frameon=False)

    figure.suptitle("Паспорт доверия предматчевого прогноза", fontsize=15)
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_coverage(curve: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "consensus_margin": "консенсус → запас",
        "confidence": "максимальная вероятность",
        "margin": "запас вероятности",
        "low_jsd": "согласие вероятностей",
    }
    colors = {
        "consensus_margin": "#0077b6",
        "confidence": "#6c757d",
        "margin": "#2a9d8f",
        "low_jsd": "#e76f51",
    }
    figure, axis = plt.subplots(figsize=(9, 6.5))
    for strategy in labels:
        selected = curve[curve["strategy"] == strategy].sort_values("coverage")
        axis.plot(
            selected["coverage"],
            selected["full_error_rate"],
            marker="o",
            linewidth=2,
            label=labels[strategy],
            color=colors[strategy],
        )
    overall = curve[curve["coverage"] == curve["coverage"].max()]["full_error_rate"].mean()
    axis.axhline(overall, color="black", linestyle="--", linewidth=1, label=f"без отказа: {overall:.1%}")
    axis.set_xlim(0.08, 1.02)
    axis.set_ylim(0.15, 0.55)
    axis.set_xlabel("покрытие: доля матчей, для которых оставлен прогноз")
    axis.set_ylabel("доля ошибок среди оставленных")
    axis.set_title("Цена права воздержаться от хрупкого прогноза")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_uncertainty(passport: pd.DataFrame, warnings: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    image = axes[0].hexbin(
        passport["full_margin"],
        passport["ensemble_jsd"],
        C=passport["full_error"].astype(float),
        reduce_C_function=np.mean,
        mincnt=4,
        gridsize=24,
        cmap="YlOrRd",
        vmin=0,
        vmax=0.8,
    )
    axes[0].axvline(CONFIG["red_margin"], color="#d62828", linestyle="--", label="красный порог запаса")
    axes[0].axvline(CONFIG["green_margin"], color="#2a9d8f", linestyle="--", label="зелёный порог запаса")
    axes[0].set_xlabel("запас full между первым и вторым исходом")
    axes[0].set_ylabel("Jensen–Shannon-расхождение моделей")
    axes[0].set_title("Средняя доля ошибок в ячейке")
    axes[0].legend(frameon=False, fontsize=8)
    figure.colorbar(image, ax=axes[0], label="доля ошибок")

    order = warnings.sort_values("roc_auc_error", ascending=True)
    signal_labels = {
        "one_minus_confidence": "низкая уверенность",
        "one_minus_margin": "малый запас",
        "normalized_entropy": "энтропия",
        "decision_disagreement": "расхождение решений",
        "ensemble_jsd": "расхождение вероятностей",
        "chosen_probability_range": "размах выбранного исхода",
        "passport_risk_percentile": "порядок паспорта",
        "red_warning": "красный уровень",
    }
    labels = [signal_labels[value] for value in order["signal"]]
    colors = ["#0077b6" if value == "passport_risk_percentile" else "#8d99ae" for value in order["signal"]]
    axes[1].barh(labels, order["roc_auc_error"], color=colors)
    axes[1].axvline(0.5, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlim(0.45, 0.75)
    axes[1].set_xlabel("ROC AUC обнаружения ошибки")
    axes[1].set_title("Что заранее предупреждает об ошибке")
    axes[1].grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(output: Path = ROOT / "results/prediction_trust") -> dict[str, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions()
    passport = attach_outcomes(calculate_trust_signals(predictions))
    tiers = build_tier_metrics(passport)
    curve = build_coverage_risk(passport)
    warnings = build_warning_metrics(passport)
    casebook = build_casebook(passport)
    frames = {
        "passport": passport,
        "tier_metrics": tiers,
        "coverage_risk": curve,
        "warning_metrics": warnings,
        "casebook": casebook,
    }
    for name, frame in frames.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    plot_overview(passport, tiers, output / "overview.png")
    plot_coverage(curve, output / "coverage_risk.png")
    plot_uncertainty(passport, warnings, output / "uncertainty_map.png")

    input_names = [
        "results/enriched_features/predictions.csv",
        "data/enriched_matches.csv",
        "docs/prediction_trust_protocol.md",
        "src/prediction_trust.py",
    ]
    output_names = [
        "passport.csv",
        "tier_metrics.csv",
        "coverage_risk.csv",
        "warning_metrics.csv",
        "casebook.csv",
        "overview.png",
        "coverage_risk.png",
        "uncertainty_map.png",
    ]
    primary = curve[curve["strategy"] == "consensus_margin"].sort_values("coverage")
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": CONFIG["run_date"],
        "analysis_type": "retrospective_selective_prediction_development",
        "models_retrained": False,
        "outcomes_used_for_tiering": False,
        "config": CONFIG,
        "n_matches": len(passport),
        "tier_counts": {
            key: int(value) for key, value in passport["trust_tier"].value_counts().items()
        },
        "overall_accuracy": float(passport["full_correct"].mean()),
        "case_counts": {
            case_type: int((casebook["case_type"] == case_type).sum())
            for case_type in CASE_TYPES
        },
        "primary_coverage_curve": primary[
            ["coverage", "full_accuracy", "full_error_rate", "rejected_error_share"]
        ].to_dict(orient="records"),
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
            "Trust thresholds were fixed before this calculation but developed on previously inspected seasons.",
            "Tier quality is descriptive and requires prospective validation without threshold changes.",
            "Abstention improves selected-subset quality at the cost of leaving fixtures unresolved.",
            "Agreement among related models is not independence and may preserve shared blind spots.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frames


def main() -> None:
    frames = run()
    tiers = frames["tier_metrics"].set_index("trust_tier")
    print(f"Prediction trust passport: {len(frames['passport'])} fixtures")
    print(tiers[["n_matches", "coverage", "full_accuracy", "captured_error_share"]].to_string())
    primary = frames["coverage_risk"]
    primary = primary[
        (primary["strategy"] == "consensus_margin")
        & (primary["requested_coverage"].isin([1.0, 0.8, 0.5]))
    ]
    print(primary[["coverage", "full_accuracy", "full_error_rate", "rejected_error_share"]].to_string(index=False))


if __name__ == "__main__":
    main()
