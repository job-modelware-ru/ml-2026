"""Build a retrospective atlas of failure modes from frozen match predictions."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from enriched_features_experiment import all_league_features, file_sha256, load_enriched
from experiment import CLASSES, ROOT


PROTOCOL_COMMIT = "ef0ddb1d50da9390d24b9b5bc6feb11e66504ed1"
KEYS = ["league", "season", "date", "home", "away", "target"]
MODELS = ["baseline", "full"]
CONFIG = {
    "protocol": "1.1",
    "run_date": "2026-10-25",
    "models": MODELS,
    "bootstrap_repeats": 2000,
    "seed": 42,
    "confidence_threshold": 0.60,
    "strong_delta_threshold": 0.25,
    "minimum_weeks": 8,
    "calibration_bins": 10,
}


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (CONFIG["seed"] + int.from_bytes(digest[:4], "big")) % (2**32)


def load_frozen_predictions(
    path: Path = ROOT / "results/enriched_features/predictions.csv",
) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    required = set(KEYS + ["model", "decision", *CLASSES])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")
    frame = frame[frame["model"].isin(MODELS)].copy()
    counts = frame.groupby(KEYS, dropna=False)["model"].agg(["count", "nunique"])
    if not ((counts["count"] == 2) & (counts["nunique"] == 2)).all():
        raise ValueError("Every fixture must have exactly one baseline and one full prediction")
    probabilities = frame[CLASSES].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities <= 0).any():
        raise ValueError("Predicted probabilities must be finite and positive")
    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Predicted probabilities do not sum to one")
    calculated = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
    if not np.array_equal(calculated, frame["decision"].to_numpy()):
        raise ValueError("Stored decisions do not match probability argmax")
    return frame.sort_values(KEYS + ["model"]).reset_index(drop=True)


def build_match_diagnostics(
    predictions: pd.DataFrame,
    enriched: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return one row per fixture without fitting or changing either model."""
    prediction_parts = []
    for model in MODELS:
        part = predictions[predictions["model"] == model].set_index(KEYS)
        columns = ["decision", *CLASSES]
        part = part[columns].rename(
            columns={
                "decision": f"{model}_decision",
                **{label: f"{model}_p_{label}" for label in CLASSES},
            }
        )
        prediction_parts.append(part)
    wide = prediction_parts[0].join(prediction_parts[1], how="inner").reset_index()

    if enriched is None:
        enriched = all_league_features(load_enriched())
    enriched = enriched.copy()
    enriched["date"] = pd.to_datetime(enriched["date"])
    feature_columns = [
        "league",
        "season",
        "date",
        "home",
        "away",
        "target",
        "home_goals",
        "away_goals",
        "home_xg",
        "away_xg",
        "elo_diff",
        "xg_history_min",
        "home_promoted",
        "away_promoted",
        "home_matches_14d",
        "away_matches_14d",
        "home_rest_days",
        "away_rest_days",
    ]
    diagnostics = wide.merge(
        enriched[feature_columns], on=KEYS, how="left", validate="one_to_one"
    )
    if diagnostics[feature_columns[6:]].isna().all(axis=1).any():
        raise ValueError("At least one frozen prediction has no enriched fixture")

    target_index = diagnostics["target"].map({label: i for i, label in enumerate(CLASSES)})
    if target_index.isna().any():
        raise ValueError("Unknown match outcome")
    target_index_array = target_index.to_numpy(dtype=int)
    one_hot = np.eye(len(CLASSES))[target_index_array]

    for model in MODELS:
        probability_columns = [f"{model}_p_{label}" for label in CLASSES]
        probability = diagnostics[probability_columns].to_numpy(dtype=float)
        true_probability = probability[np.arange(len(diagnostics)), target_index_array]
        diagnostics[f"{model}_true_probability"] = true_probability
        diagnostics[f"{model}_log_loss"] = -np.log(true_probability)
        diagnostics[f"{model}_brier"] = np.square(probability - one_hot).sum(axis=1)
        diagnostics[f"{model}_confidence"] = probability.max(axis=1)
        diagnostics[f"{model}_correct"] = (
            diagnostics[f"{model}_decision"] == diagnostics["target"]
        )

    diagnostics["delta_log_loss"] = (
        diagnostics["full_log_loss"] - diagnostics["baseline_log_loss"]
    )
    diagnostics["delta_brier"] = diagnostics["full_brier"] - diagnostics["baseline_brier"]
    diagnostics["calendar_week"] = diagnostics["date"].dt.to_period("W-SUN").astype(str)
    diagnostics["baseline_confidence_band"] = pd.cut(
        diagnostics["baseline_confidence"],
        [-np.inf, 0.40, 0.50, 0.60, np.inf],
        labels=["<0.40", "0.40-0.50", "0.50-0.60", ">=0.60"],
        right=False,
    ).astype(str)
    diagnostics["elo_balance"] = pd.cut(
        diagnostics["elo_diff"].abs(),
        [-np.inf, 50, 150, np.inf],
        labels=["<50", "50-149", ">=150"],
        right=False,
    ).astype(str)
    diagnostics["xg_depth"] = pd.cut(
        diagnostics["xg_history_min"],
        [-1, 3, 5, 6],
        labels=["0-2", "3-4", "5"],
        right=False,
    ).astype(str)
    diagnostics["promoted_team"] = np.where(
        (diagnostics["home_promoted"] == 1) | (diagnostics["away_promoted"] == 1),
        "at_least_one",
        "none",
    )
    diagnostics["congestion"] = np.where(
        (diagnostics["home_matches_14d"] >= 2)
        | (diagnostics["away_matches_14d"] >= 2),
        "at_least_two",
        "zero_or_one",
    )

    diagnostics = diagnostics.sort_values(
        ["league", "season", "date", "home", "away"]
    ).reset_index(drop=True)
    within_fold = diagnostics.groupby(["league", "season"], sort=False).cumcount()
    fold_size = diagnostics.groupby(["league", "season"], sort=False)["target"].transform("size")
    third = np.minimum((3 * within_fold / fold_size).astype(int), 2)
    diagnostics["season_phase"] = np.asarray(["first", "middle", "final"])[third]

    same = diagnostics["baseline_decision"] == diagnostics["full_decision"]
    baseline_correct = diagnostics["baseline_correct"]
    full_correct = diagnostics["full_correct"]
    diagnostics["decision_agreement"] = np.select(
        [same, ~baseline_correct & full_correct, baseline_correct & ~full_correct],
        ["same_decision", "full_rescue", "full_regression"],
        default="different_both_wrong",
    )
    diagnostics["error_flow"] = np.select(
        [
            baseline_correct & full_correct,
            ~baseline_correct & ~full_correct,
            ~baseline_correct & full_correct,
            baseline_correct & ~full_correct,
        ],
        ["both_correct", "both_wrong", "full_rescue", "full_regression"],
        default="invalid",
    )
    if (diagnostics["error_flow"] == "invalid").any():
        raise ValueError("Could not classify decision flow")
    return diagnostics


def weekly_bootstrap_interval(group: pd.DataFrame, axis: str, value: object) -> tuple[float, float]:
    weekly = group.groupby("calendar_week")["delta_log_loss"].agg(["sum", "count"])
    rng = np.random.default_rng(stable_seed(axis, value))
    chosen = rng.integers(0, len(weekly), size=(CONFIG["bootstrap_repeats"], len(weekly)))
    sums = weekly["sum"].to_numpy()[chosen].sum(axis=1)
    counts = weekly["count"].to_numpy()[chosen].sum(axis=1)
    samples = sums / counts
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def summarize_group(axis: str, value: object, group: pd.DataFrame) -> dict[str, object]:
    low, high = weekly_bootstrap_interval(group, axis, value)
    draws = group["target"] == "D"
    draw_count = int(draws.sum())
    return {
        "axis": axis,
        "value": value,
        "n_matches": len(group),
        "n_weeks": group["calendar_week"].nunique(),
        "small_week_count": group["calendar_week"].nunique() < CONFIG["minimum_weeks"],
        "actual_draw_share": float(draws.mean()),
        "baseline_accuracy": float(group["baseline_correct"].mean()),
        "full_accuracy": float(group["full_correct"].mean()),
        "baseline_log_loss": float(group["baseline_log_loss"].mean()),
        "full_log_loss": float(group["full_log_loss"].mean()),
        "delta_log_loss": float(group["delta_log_loss"].mean()),
        "ci95_low": low,
        "ci95_high": high,
        "baseline_brier": float(group["baseline_brier"].mean()),
        "full_brier": float(group["full_brier"].mean()),
        "baseline_mean_confidence": float(group["baseline_confidence"].mean()),
        "full_mean_confidence": float(group["full_confidence"].mean()),
        "baseline_draw_recall": (
            float((group.loc[draws, "baseline_decision"] == "D").mean())
            if draw_count
            else np.nan
        ),
        "full_draw_recall": (
            float((group.loc[draws, "full_decision"] == "D").mean())
            if draw_count
            else np.nan
        ),
    }


def build_strata_metrics(diagnostics: pd.DataFrame) -> pd.DataFrame:
    axes = [
        ("league", "league"),
        ("season", "season"),
        ("actual_outcome", "target"),
        ("baseline_confidence", "baseline_confidence_band"),
        ("elo_balance", "elo_balance"),
        ("xg_depth", "xg_depth"),
        ("promoted_team", "promoted_team"),
        ("congestion", "congestion"),
        ("season_phase", "season_phase"),
        ("decision_agreement", "decision_agreement"),
    ]
    rows = [summarize_group("overall", "all", diagnostics)]
    for axis, column in axes:
        for value, group in diagnostics.groupby(column, sort=False, observed=True):
            rows.append(summarize_group(axis, value, group))
    return pd.DataFrame(rows)


def build_calibration(diagnostics: pd.DataFrame) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, CONFIG["calibration_bins"] + 1)
    rows = []
    for model in MODELS:
        scopes = {
            "top_label": (
                diagnostics[f"{model}_confidence"].to_numpy(),
                diagnostics[f"{model}_correct"].astype(float).to_numpy(),
            )
        }
        for label in CLASSES:
            scopes[f"class_{label}"] = (
                diagnostics[f"{model}_p_{label}"].to_numpy(),
                (diagnostics["target"] == label).astype(float).to_numpy(),
            )
        for scope, (probability, observed) in scopes.items():
            indices = np.digitize(probability, edges[1:-1], right=True)
            for index in range(CONFIG["calibration_bins"]):
                selected = indices == index
                count = int(selected.sum())
                mean_probability = float(probability[selected].mean()) if count else np.nan
                observed_frequency = float(observed[selected].mean()) if count else np.nan
                rows.append(
                    {
                        "model": model,
                        "scope": scope,
                        "bin": index + 1,
                        "lower": float(edges[index]),
                        "upper": float(edges[index + 1]),
                        "n": count,
                        "mean_probability": mean_probability,
                        "observed_frequency": observed_frequency,
                        "calibration_gap": (
                            observed_frequency - mean_probability if count else np.nan
                        ),
                    }
                )
    return pd.DataFrame(rows)


def build_confusion(diagnostics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for actual in CLASSES:
            denominator = int((diagnostics["target"] == actual).sum())
            for predicted in CLASSES:
                count = int(
                    (
                        (diagnostics["target"] == actual)
                        & (diagnostics[f"{model}_decision"] == predicted)
                    ).sum()
                )
                rows.append(
                    {
                        "model": model,
                        "actual": actual,
                        "predicted": predicted,
                        "count": count,
                        "share_within_actual": count / denominator,
                    }
                )
    return pd.DataFrame(rows)


def build_casebook(diagnostics: pd.DataFrame) -> pd.DataFrame:
    common_columns = [
        *KEYS,
        "home_goals",
        "away_goals",
        "home_xg",
        "away_xg",
        "baseline_decision",
        "full_decision",
        *[f"baseline_p_{label}" for label in CLASSES],
        *[f"full_p_{label}" for label in CLASSES],
        "baseline_confidence",
        "full_confidence",
        "baseline_log_loss",
        "full_log_loss",
        "delta_log_loss",
        "elo_diff",
        "xg_history_min",
        "promoted_team",
        "congestion",
        "season_phase",
    ]
    cases = []

    def add(mask: pd.Series, case_type: str, model: str, ranking: pd.Series) -> None:
        selected = diagnostics.loc[mask, common_columns].copy()
        selected.insert(0, "case_type", case_type)
        selected.insert(1, "model", model)
        selected["ranking_value"] = ranking.loc[mask].to_numpy()
        selected = selected.sort_values(
            ["ranking_value", "date", "home", "away"],
            ascending=[False, True, True, True],
        )
        selected["rank"] = np.arange(1, len(selected) + 1)
        selected["selected_for_report"] = selected["rank"] <= 10
        cases.append(selected)

    for model in MODELS:
        add(
            (~diagnostics[f"{model}_correct"])
            & (diagnostics[f"{model}_confidence"] >= CONFIG["confidence_threshold"]),
            "confident_error",
            model,
            diagnostics[f"{model}_confidence"],
        )
    add(
        (~diagnostics["baseline_correct"]) & diagnostics["full_correct"],
        "full_rescue",
        "comparison",
        diagnostics["delta_log_loss"].abs(),
    )
    add(
        diagnostics["baseline_correct"] & (~diagnostics["full_correct"]),
        "full_regression",
        "comparison",
        diagnostics["delta_log_loss"].abs(),
    )
    add(
        diagnostics["delta_log_loss"] <= -CONFIG["strong_delta_threshold"],
        "strong_probability_improvement",
        "comparison",
        -diagnostics["delta_log_loss"],
    )
    add(
        diagnostics["delta_log_loss"] >= CONFIG["strong_delta_threshold"],
        "strong_probability_harm",
        "comparison",
        diagnostics["delta_log_loss"],
    )
    return pd.concat(cases, ignore_index=True)


def plot_overview(
    diagnostics: pd.DataFrame,
    strata: pd.DataFrame,
    confusion: pd.DataFrame,
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"baseline": "#68737d", "full": "#247ba0"}
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))

    flow_order = ["both_correct", "both_wrong", "full_rescue", "full_regression"]
    flow_labels = ["обе верны", "обе ошиблись", "full исправила", "full сломала"]
    counts = diagnostics["error_flow"].value_counts().reindex(flow_order, fill_value=0)
    bars = axes[0, 0].barh(flow_labels, counts, color=["#59a14f", "#e15759", "#4e79a7", "#f28e2b"])
    axes[0, 0].bar_label(bars, padding=4)
    axes[0, 0].set_title("Переходы между решениями моделей")
    axes[0, 0].set_xlabel("число матчей")

    confidence = strata[strata["axis"] == "baseline_confidence"].set_index("value")
    confidence_order = ["<0.40", "0.40-0.50", "0.50-0.60", ">=0.60"]
    positions = np.arange(len(confidence_order))
    width = 0.36
    axes[0, 1].bar(
        positions - width / 2,
        confidence.reindex(confidence_order)["baseline_accuracy"],
        width,
        label="baseline",
        color=colors["baseline"],
    )
    axes[0, 1].bar(
        positions + width / 2,
        confidence.reindex(confidence_order)["full_accuracy"],
        width,
        label="full",
        color=colors["full"],
    )
    axes[0, 1].set_xticks(positions, confidence_order)
    axes[0, 1].set_ylim(0, 0.85)
    axes[0, 1].set_ylabel("accuracy")
    axes[0, 1].set_title("Точность по исходной уверенности")
    axes[0, 1].legend(frameon=False)

    for axis, model in zip(axes[1], MODELS):
        matrix = (
            confusion[confusion["model"] == model]
            .pivot(index="actual", columns="predicted", values="share_within_actual")
            .reindex(index=CLASSES, columns=CLASSES)
        )
        axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for row in range(len(CLASSES)):
            for column in range(len(CLASSES)):
                value = matrix.iloc[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.55 else "black",
                )
        axis.set_xticks(range(len(CLASSES)), CLASSES)
        axis.set_yticks(range(len(CLASSES)), CLASSES)
        axis.set_xlabel("выбранный исход")
        axis.set_ylabel("фактический исход")
        axis.set_title(f"Матрица решений: {model}")
    figure.suptitle("Атлас ошибок: 3 198 предматчевых прогнозов", fontsize=15)
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.08, top=0.92, hspace=0.33, wspace=0.27)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_strata(strata: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_order = [
        "league",
        "actual_outcome",
        "elo_balance",
        "xg_depth",
        "promoted_team",
        "congestion",
        "season_phase",
    ]
    selected = strata[strata["axis"].isin(axes_order)].copy()
    selected["axis_order"] = selected["axis"].map({name: i for i, name in enumerate(axes_order)})
    selected = selected.sort_values(["axis_order", "value"]).reset_index(drop=True)
    axis_labels = {
        "league": "лига",
        "actual_outcome": "исход",
        "elo_balance": "|ΔElo|",
        "xg_depth": "xG-история",
        "promoted_team": "новичок",
        "congestion": "плотность",
        "season_phase": "часть сезона",
    }
    value_labels = {
        "bundesliga": "Бундеслига",
        "epl": "АПЛ",
        "laliga": "Ла Лига",
        "A": "победа гостей",
        "D": "ничья",
        "H": "победа хозяев",
        "at_least_one": "есть",
        "none": "нет",
        "at_least_two": "≥2 матча за 14 дней",
        "zero_or_one": "0–1 матч за 14 дней",
        "first": "первая треть",
        "middle": "средняя треть",
        "final": "последняя треть",
    }
    labels = [
        f"{axis_labels[axis]}: {value_labels.get(value, value)}  (n={n})"
        for axis, value, n in selected[["axis", "value", "n_matches"]].itertuples(index=False)
    ]
    positions = np.arange(len(selected))
    figure, axis = plt.subplots(figsize=(10, 10))
    color = np.where(selected["delta_log_loss"] < 0, "#2a9d8f", "#e76f51")
    axis.errorbar(
        selected["delta_log_loss"],
        positions,
        xerr=np.vstack(
            [
                selected["delta_log_loss"] - selected["ci95_low"],
                selected["ci95_high"] - selected["delta_log_loss"],
            ]
        ),
        fmt="none",
        ecolor="#8d99ae",
        capsize=3,
        linewidth=1.2,
    )
    axis.scatter(selected["delta_log_loss"], positions, c=color, s=45, zorder=3)
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.set_yticks(positions, labels, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("full − baseline: средняя индивидуальная log loss")
    axis.set_title("Где полный набор улучшает и ухудшает вероятности\n(описательный недельный bootstrap, 95%)")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_calibration(calibration: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    colors = {"baseline": "#68737d", "full": "#247ba0"}
    for model in MODELS:
        selected = calibration[
            (calibration["model"] == model)
            & (calibration["scope"] == "top_label")
            & (calibration["n"] > 0)
        ]
        axis.plot(
            selected["mean_probability"],
            selected["observed_frequency"],
            marker="o",
            linewidth=2,
            label=model,
            color=colors[model],
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="идеальная калибровка")
    axis.set_xlim(0.30, 1.00)
    axis.set_ylim(0.30, 1.02)
    axis.set_xlabel("средняя уверенность в выбранном исходе")
    axis.set_ylabel("доля правильных решений")
    axis.set_title("Надёжность максимальной вероятности")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(output: Path = ROOT / "results/error_atlas") -> dict[str, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    predictions = load_frozen_predictions()
    diagnostics = build_match_diagnostics(predictions)
    strata = build_strata_metrics(diagnostics)
    calibration = build_calibration(diagnostics)
    confusion = build_confusion(diagnostics)
    casebook = build_casebook(diagnostics)

    frames = {
        "match_diagnostics": diagnostics,
        "strata_metrics": strata,
        "calibration": calibration,
        "confusion": confusion,
        "casebook": casebook,
    }
    for name, frame in frames.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    plot_overview(diagnostics, strata, confusion, output / "overview.png")
    plot_strata(strata, output / "strata_deltas.png")
    plot_calibration(calibration, output / "calibration.png")

    overall = strata[(strata["axis"] == "overall") & (strata["value"] == "all")].iloc[0]
    case_counts = (
        casebook.groupby(["case_type", "model"]).size().rename("count").reset_index()
    )
    input_names = [
        "results/enriched_features/predictions.csv",
        "data/enriched_matches.csv",
        "docs/error_atlas_protocol.md",
        "src/error_atlas.py",
    ]
    output_names = [
        "match_diagnostics.csv",
        "strata_metrics.csv",
        "calibration.csv",
        "confusion.csv",
        "casebook.csv",
        "overview.png",
        "strata_deltas.png",
        "calibration.png",
    ]
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": CONFIG["run_date"],
        "analysis_type": "retrospective_diagnostic",
        "models_retrained": False,
        "config": CONFIG,
        "n_matches": len(diagnostics),
        "leagues": sorted(diagnostics["league"].unique()),
        "seasons": sorted(diagnostics["season"].unique()),
        "aggregate": {
            "baseline_accuracy": float(overall["baseline_accuracy"]),
            "full_accuracy": float(overall["full_accuracy"]),
            "baseline_log_loss": float(overall["baseline_log_loss"]),
            "full_log_loss": float(overall["full_log_loss"]),
            "delta_log_loss": float(overall["delta_log_loss"]),
            "ci95_low": float(overall["ci95_low"]),
            "ci95_high": float(overall["ci95_high"]),
            "baseline_brier": float(overall["baseline_brier"]),
            "full_brier": float(overall["full_brier"]),
        },
        "decision_flow": {
            key: int(value) for key, value in diagnostics["error_flow"].value_counts().items()
        },
        "case_counts": case_counts.to_dict(orient="records"),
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
            "All fixtures were already inspected during retrospective model development.",
            "The many strata are descriptive and were not multiplicity-adjusted.",
            "Weekly resampling does not capture every dependency between team fixtures.",
            "Illustrative cases explain mechanisms but do not estimate future frequency.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frames


def main() -> None:
    frames = run()
    overall = frames["strata_metrics"].iloc[0]
    print(
        f"Error atlas: {len(frames['match_diagnostics'])} fixtures; "
        f"delta log loss={overall['delta_log_loss']:+.6f} "
        f"[{overall['ci95_low']:+.6f}, {overall['ci95_high']:+.6f}]"
    )
    print(frames["match_diagnostics"]["error_flow"].value_counts().to_string())


if __name__ == "__main__":
    main()
