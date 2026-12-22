"""Causal xG and schedule-feature ablation across three football leagues."""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from advanced_experiment import probabilities, reliability
from draw_experiment import decisions, evaluate
from experiment import CLASSES, FEATURES, ROOT


PROTOCOL_COMMIT = "91e29cfa602b7c4060b740c77ba833933597967e"
XG_FEATURES = ["xg_for_diff", "xg_against_diff", "xg_history_min"]
CONTEXT_FEATURES = ["rest_days_diff", "matches_14d_diff", "promoted_diff"]
GROUPS = {
    "baseline": FEATURES,
    "xg": FEATURES + XG_FEATURES,
    "context": FEATURES + CONTEXT_FEATURES,
    "full": FEATURES + XG_FEATURES + CONTEXT_FEATURES,
}
CONFIG = {
    "protocol": "0.9",
    "leagues": ["epl", "bundesliga", "laliga"],
    "test_seasons": ["2022-2023", "2023-2024", "2024-2025"],
    "C_grid": [0.1, 1.0, 10.0],
    "bootstrap_repeats": 5000,
    "seed": 42,
    "calibration_bins": 10,
    "xg_default": [1.3, 1.3],
    "history_length": 5,
    "congestion_window_days": 14,
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_enriched(path: Path = ROOT / "data/enriched_matches.csv") -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    required = {
        "league", "season", "date", "home", "away", "home_goals", "away_goals",
        "home_xg", "away_xg",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing enriched columns: {missing}")
    for column in ["home_goals", "away_goals", "home_xg", "away_xg"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[["league", "season", "date", "home", "away", "home_goals", "away_goals"]].isna().any().any():
        raise ValueError("Missing required fixture values")
    if frame.duplicated(["league", "season", "home", "away"]).any():
        raise ValueError("Duplicate enriched fixture")
    if (frame[["home_goals", "away_goals"]] < 0).any().any():
        raise ValueError("Negative score")
    complete_xg = frame[["home_xg", "away_xg"]].notna().all(axis=1)
    if (frame.loc[complete_xg, ["home_xg", "away_xg"]] < 0).any().any():
        raise ValueError("Negative xG")
    frame["target"] = np.where(
        frame["home_goals"] > frame["away_goals"],
        "H",
        np.where(frame["home_goals"] == frame["away_goals"], "D", "A"),
    )
    return frame.sort_values(["league", "date", "home", "away"]).reset_index(drop=True)


def promoted_teams(frame: pd.DataFrame) -> dict[str, set[str]]:
    seasons = sorted(frame["season"].unique())
    teams = {
        season: set(frame.loc[frame["season"] == season, ["home", "away"]].stack())
        for season in seasons
    }
    promoted = {seasons[0]: set()}
    for previous, season in zip(seasons, seasons[1:]):
        promoted[season] = teams[season] - teams[previous]
    return promoted


def make_enriched_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build features for one league; an entire date is frozen before updates."""
    if "league" in frame and frame["league"].nunique() > 1:
        raise ValueError("Features must be built separately for each league")
    data = frame.sort_values(["date", "home", "away"]).copy()
    data["date"] = pd.to_datetime(data["date"])
    history = defaultdict(lambda: deque(maxlen=CONFIG["history_length"]))
    xg_history = defaultdict(lambda: deque(maxlen=CONFIG["history_length"]))
    ratings = defaultdict(lambda: 1500.0)
    last_match: dict[str, pd.Timestamp] = {}
    recent_dates = defaultdict(deque)
    promoted = promoted_teams(data)
    rows = []

    def form_average(values: deque) -> np.ndarray:
        return np.mean(values, axis=0) if values else np.array([1.0, 1.3, 1.3])

    def xg_average(values: deque) -> np.ndarray:
        return np.mean(values, axis=0) if values else np.array(CONFIG["xg_default"])

    def rest_days(team: str, date: pd.Timestamp) -> int:
        if team not in last_match:
            return 30
        return int(np.clip((date - last_match[team]).days, 1, 30))

    def previous_14_days(team: str, date: pd.Timestamp) -> int:
        dates = recent_dates[team]
        while dates and (date - dates[0]).days > CONFIG["congestion_window_days"]:
            dates.popleft()
        return len(dates)

    for date, batch in data.groupby("date", sort=True):
        for index, match in batch.iterrows():
            home_history, away_history = history[match.home], history[match.away]
            home_xg_history, away_xg_history = xg_history[match.home], xg_history[match.away]
            form_delta = form_average(home_history) - form_average(away_history)
            xg_delta = xg_average(home_xg_history) - xg_average(away_xg_history)
            home_rest = rest_days(match.home, date)
            away_rest = rest_days(match.away, date)
            home_recent = previous_14_days(match.home, date)
            away_recent = previous_14_days(match.away, date)
            home_promoted = int(match.home in promoted[match.season])
            away_promoted = int(match.away in promoted[match.season])
            rows.append(
                {
                    "idx": index,
                    "elo_diff": ratings[match.home] - ratings[match.away],
                    "points_diff": form_delta[0],
                    "goals_for_diff": form_delta[1],
                    "goals_against_diff": form_delta[2],
                    "history_min": min(len(home_history), len(away_history)),
                    "xg_for_diff": xg_delta[0],
                    "xg_against_diff": xg_delta[1],
                    "xg_history_min": min(len(home_xg_history), len(away_xg_history)),
                    "home_rest_days": home_rest,
                    "away_rest_days": away_rest,
                    "rest_days_diff": home_rest - away_rest,
                    "home_matches_14d": home_recent,
                    "away_matches_14d": away_recent,
                    "matches_14d_diff": home_recent - away_recent,
                    "home_promoted": home_promoted,
                    "away_promoted": away_promoted,
                    "promoted_diff": home_promoted - away_promoted,
                }
            )

        rating_updates = defaultdict(float)
        for _, match in batch.iterrows():
            home_goals, away_goals = match.home_goals, match.away_goals
            score = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
            expected = 1 / (1 + 10 ** (-(ratings[match.home] + 80 - ratings[match.away]) / 400))
            change = 20 * (score - expected)
            rating_updates[match.home] += change
            rating_updates[match.away] -= change
            history[match.home].append(
                (3 if home_goals > away_goals else 1 if home_goals == away_goals else 0, home_goals, away_goals)
            )
            history[match.away].append(
                (3 if away_goals > home_goals else 1 if home_goals == away_goals else 0, away_goals, home_goals)
            )
            if pd.notna(match.home_xg) and pd.notna(match.away_xg):
                xg_history[match.home].append((match.home_xg, match.away_xg))
                xg_history[match.away].append((match.away_xg, match.home_xg))
            last_match[match.home] = date
            last_match[match.away] = date
            recent_dates[match.home].append(date)
            recent_dates[match.away].append(date)
        for team, change in rating_updates.items():
            ratings[team] += change

    return data.join(pd.DataFrame(rows).set_index("idx"))


def all_league_features(frame: pd.DataFrame) -> pd.DataFrame:
    groups = []
    for league, part in frame.groupby("league", sort=True):
        built = make_enriched_features(part.reset_index(drop=True))
        built["league"] = league
        groups.append(built)
    return pd.concat(groups, ignore_index=True).sort_values(
        ["league", "date", "home", "away"]
    ).reset_index(drop=True)


def new_classifier(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def paired_comparisons(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = ["league", "season", "date", "home", "away", "target"]
    indexed = {
        name: part.set_index(keys).sort_index()
        for name, part in predictions.groupby("model")
    }
    reference = indexed["baseline"]
    fold_names = [
        (league, season)
        for league in CONFIG["leagues"]
        for season in CONFIG["test_seasons"]
    ]
    rows = []
    alpha = 0.05 / 3
    for candidate in ["xg", "context", "full"]:
        left = indexed[candidate].reindex(reference.index)
        if left[CLASSES].isna().any().any():
            raise ValueError(f"{candidate}: predictions do not align with baseline")
        target = np.array([CLASSES.index(value) for value in reference.index.get_level_values("target")])
        candidate_p = left[CLASSES].to_numpy()
        baseline_p = reference[CLASSES].to_numpy()
        delta = -np.log(candidate_p[np.arange(len(target)), target]) + np.log(
            baseline_p[np.arange(len(target)), target]
        )
        league_values = reference.index.get_level_values("league").to_numpy()
        season_values = reference.index.get_level_values("season").to_numpy()
        date_values = pd.to_datetime(reference.index.get_level_values("date"))
        observed = []
        sample_columns = []
        counts = []
        rng = np.random.default_rng(CONFIG["seed"])
        for league, season in fold_names:
            mask = (league_values == league) & (season_values == season)
            positions = np.flatnonzero(mask)
            weeks = date_values[mask].to_period("W").astype(str)
            blocks = [positions[np.flatnonzero(weeks == week)] for week in sorted(set(weeks))]
            if not blocks:
                raise ValueError(f"No bootstrap blocks for {league} {season}")
            observed.append(float(delta[positions].mean()))
            counts.append(len(positions))
            samples = []
            for _ in range(CONFIG["bootstrap_repeats"]):
                chosen = rng.integers(0, len(blocks), len(blocks))
                selected = np.concatenate([blocks[index] for index in chosen])
                samples.append(float(delta[selected].mean()))
            sample_columns.append(samples)
        observed = np.asarray(observed)
        sampled = np.asarray(sample_columns).T
        scopes = [("equal_weight_folds", np.arange(len(fold_names)))]
        scopes.extend(
            (f"league:{league}", np.array([i for i, value in enumerate(fold_names) if value[0] == league]))
            for league in CONFIG["leagues"]
        )
        scopes.extend(
            (f"season:{season}", np.array([i for i, value in enumerate(fold_names) if value[1] == season]))
            for season in CONFIG["test_seasons"]
        )
        for scope, selected_folds in scopes:
            distribution = sampled[:, selected_folds].mean(axis=1)
            low, high = np.quantile(distribution, [0.025, 0.975])
            adjusted_low, adjusted_high = np.quantile(
                distribution, [alpha / 2, 1 - alpha / 2]
            )
            is_primary = candidate == "xg" and scope == "equal_weight_folds"
            point = float(observed[selected_folds].mean())
            rows.append(
                {
                    "scope": scope,
                    "candidate": candidate,
                    "reference": "baseline",
                    "metric": "log_loss",
                    "delta": point,
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "ci_bonferroni_low": float(adjusted_low),
                    "ci_bonferroni_high": float(adjusted_high),
                    "n_folds": len(selected_folds),
                    "n_matches": int(sum(counts[index] for index in selected_folds)),
                    "primary": is_primary,
                    "hypothesis_supported": bool(is_primary and point < 0 and high < 0),
                }
            )
    return pd.DataFrame(rows)


def descriptive_strata(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = ["league", "season", "date", "home", "away", "target"]
    baseline = predictions[predictions["model"] == "baseline"].set_index(keys).sort_index()
    candidate = predictions[predictions["model"] == "xg"].set_index(keys).sort_index()
    candidate = candidate.reindex(baseline.index)
    target = np.array([CLASSES.index(value) for value in baseline.index.get_level_values("target")])
    delta = -np.log(candidate[CLASSES].to_numpy()[np.arange(len(target)), target]) + np.log(
        baseline[CLASSES].to_numpy()[np.arange(len(target)), target]
    )
    attributes = candidate.copy()
    attributes["delta"] = delta
    attributes["xg_depth"] = pd.cut(
        attributes["xg_history_min"], [-1, 2, 4, 5], labels=["0-2", "3-4", "5"]
    ).astype(str)
    attributes["promoted"] = np.where(
        (attributes["home_promoted"] == 1) | (attributes["away_promoted"] == 1),
        "at_least_one",
        "none",
    )
    attributes["congestion"] = np.where(
        (attributes["home_matches_14d"] >= 2) | (attributes["away_matches_14d"] >= 2),
        "at_least_two",
        "zero_or_one",
    )
    rows = []
    for stratum, column in [
        ("xg_depth", "xg_depth"),
        ("promoted_team", "promoted"),
        ("league_match_congestion", "congestion"),
    ]:
        for value, group in attributes.groupby(column, observed=True):
            rows.append(
                {
                    "candidate": "xg",
                    "reference": "baseline",
                    "stratum": stratum,
                    "value": value,
                    "n_matches": len(group),
                    "delta_log_loss": float(group["delta"].mean()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    output = ROOT / "results/enriched_features"
    output.mkdir(parents=True, exist_ok=True)
    data = all_league_features(load_enriched())
    metrics_rows = []
    prediction_rows = []
    tuning_rows = []
    split_rows = []

    for league in CONFIG["leagues"]:
        league_data = data[data["league"] == league]
        seasons = sorted(league_data["season"].unique())
        for test_season in CONFIG["test_seasons"]:
            validation_season = seasons[seasons.index(test_season) - 1]
            fit = league_data[league_data["season"] < validation_season]
            validation = league_data[league_data["season"] == validation_season]
            train = league_data[league_data["season"] < test_season]
            test = league_data[league_data["season"] == test_season]
            if not fit["date"].max() < validation["date"].min():
                raise ValueError(f"{league} {test_season}: fit reaches validation")
            if not validation["date"].max() < test["date"].min():
                raise ValueError(f"{league} {test_season}: validation reaches test")
            split_rows.append(
                {
                    "league": league,
                    "test_season": test_season,
                    "validation_season": validation_season,
                    "n_fit": len(fit),
                    "n_validation": len(validation),
                    "n_refit": len(train),
                    "n_test": len(test),
                    "fit_max_date": str(fit["date"].max().date()),
                    "validation_min_date": str(validation["date"].min().date()),
                    "validation_max_date": str(validation["date"].max().date()),
                    "test_min_date": str(test["date"].min().date()),
                    "test_max_date": str(test["date"].max().date()),
                }
            )
            for group_name, columns in GROUPS.items():
                candidates = []
                for c in CONFIG["C_grid"]:
                    model = new_classifier(c).fit(fit[columns], fit["target"])
                    loss = log_loss(
                        validation["target"],
                        probabilities(model, validation[columns]),
                        labels=CLASSES,
                    )
                    candidates.append((loss, c))
                    tuning_rows.append(
                        {
                            "league": league,
                            "test_season": test_season,
                            "validation_season": validation_season,
                            "group": group_name,
                            "C": c,
                            "validation_log_loss": loss,
                            "n_fit": len(fit),
                            "n_validation": len(validation),
                            "fit_max_date": str(fit["date"].max().date()),
                            "validation_min_date": str(validation["date"].min().date()),
                        }
                    )
                _, selected_c = min(candidates, key=lambda item: (item[0], item[1]))
                for row in tuning_rows[-len(CONFIG["C_grid"]):]:
                    row["selected"] = row["C"] == selected_c
                model = new_classifier(selected_c).fit(train[columns], train["target"])
                predicted = probabilities(model, test[columns])
                if not np.isfinite(predicted).all() or (predicted <= 0).any():
                    raise ValueError("Invalid predicted probability")
                if not np.allclose(predicted.sum(axis=1), 1):
                    raise ValueError("Predicted probabilities do not sum to one")
                action = decisions(predicted)
                _, ece = reliability(test["target"], predicted, CONFIG["calibration_bins"])
                recall = recall_score(
                    test["target"], action, labels=CLASSES, average=None, zero_division=0
                )
                metrics_rows.append(
                    {
                        "league": league,
                        "season": test_season,
                        "model": group_name,
                        "selected_C": selected_c,
                        "n_train": len(train),
                        "n_test": len(test),
                        "ece_macro": ece,
                        **evaluate(test["target"], predicted, action),
                        **dict(zip(["recall_A", "recall_D_class", "recall_H"], recall)),
                    }
                )
                for match, probability, choice in zip(test.itertuples(), predicted, action):
                    prediction_rows.append(
                        {
                            "league": league,
                            "season": test_season,
                            "date": str(match.date.date()),
                            "home": match.home,
                            "away": match.away,
                            "target": match.target,
                            "model": group_name,
                            "decision": choice,
                            "xg_history_min": match.xg_history_min,
                            "home_promoted": match.home_promoted,
                            "away_promoted": match.away_promoted,
                            "home_matches_14d": match.home_matches_14d,
                            "away_matches_14d": match.away_matches_14d,
                            **dict(zip(CLASSES, map(float, probability))),
                        }
                    )
            print(f"{league} {test_season}: {len(test)} fixtures", flush=True)

    metrics_frame = pd.DataFrame(metrics_rows)
    prediction_frame = pd.DataFrame(prediction_rows)
    tuning_frame = pd.DataFrame(tuning_rows)
    splits_frame = pd.DataFrame(split_rows)
    comparisons = paired_comparisons(prediction_frame)
    strata = descriptive_strata(prediction_frame)
    tuning_frame.to_csv(output / "tuning.csv", index=False)
    splits_frame.to_csv(output / "splits.csv", index=False)
    metrics_frame.to_csv(output / "metrics.csv", index=False)
    prediction_frame.to_csv(output / "predictions.csv", index=False)
    comparisons.to_csv(output / "comparisons.csv", index=False)
    strata.to_csv(output / "strata.csv", index=False)

    primary = comparisons[comparisons["primary"]].iloc[0]
    manifest = json.loads((ROOT / "data/enriched_manifest.json").read_text(encoding="utf-8"))
    inputs = [
        "data/enriched_matches.csv",
        "data/enriched_manifest.json",
        "docs/enriched_features_protocol.md",
        "src/import_enriched_data.py",
        "src/enriched_features_experiment.py",
        "src/experiment.py",
    ]
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": "2026-10-18",
        "config": CONFIG,
        "feature_groups": GROUPS,
        "source_commit": manifest["source_commit"],
        "evaluation_fixtures": int(metrics_frame[metrics_frame["model"] == "baseline"]["n_test"].sum()),
        "evaluations": len(metrics_frame),
        "tuning_evaluations": len(tuning_frame),
        "prediction_rows": len(prediction_frame),
        "primary_result": {
            "delta_log_loss_xg_minus_baseline": float(primary["delta"]),
            "ci95_low": float(primary["ci95_low"]),
            "ci95_high": float(primary["ci95_high"]),
            "hypothesis_supported": bool(primary["hypothesis_supported"]),
        },
        "provenance": {
            "inputs": {name: file_sha256(ROOT / name) for name in inputs},
            "normalized_data_sha256": manifest["normalized_sha256"],
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": sklearn.__version__,
            },
        },
        "limitations": [
            "Retrospective development on seasons already inspected in earlier studies.",
            "xG is a provider estimate and its methodology can change over time.",
            "Schedule features include league matches only, not cups or continental competitions.",
            "Weekly bootstrap does not capture all dependence between a team's matches.",
            "The single missing xG fixture skips both teams' xG-history update without imputation.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = list(GROUPS)
    means = metrics_frame.groupby("model")["log_loss"].mean().reindex(order)
    axes[0].bar(order, means, color=["#777777", "#4c78a8", "#f2cf5b", "#54a24b"])
    axes[0].set_ylabel("Mean fold log loss (lower is better)")
    axes[0].set_title("Absolute quality across 9 folds")
    axes[0].tick_params(axis="x", rotation=20)
    for index, value in enumerate(means):
        axes[0].text(index, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)

    aggregate = comparisons[comparisons["scope"] == "equal_weight_folds"].set_index("candidate").loc[["xg", "context", "full"]]
    positions = np.arange(len(aggregate))
    axes[1].errorbar(
        aggregate["delta"],
        positions,
        xerr=np.vstack([
            aggregate["delta"] - aggregate["ci95_low"],
            aggregate["ci95_high"] - aggregate["delta"],
        ]),
        fmt="o",
        capsize=4,
    )
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_yticks(positions, aggregate.index)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Delta log loss vs baseline")
    axes[1].set_title("Stratified weekly bootstrap, 95% CI")
    figure.suptitle("Causal xG and schedule features")
    figure.tight_layout()
    figure.savefig(output / "feature_comparison.png", dpi=160)

    print(metrics_frame.groupby("model")[["log_loss", "brier", "ece_macro", "accuracy", "macro_f1", "recall_D"]].mean().to_string())
    print(comparisons[comparisons["scope"] == "equal_weight_folds"].to_string(index=False))


if __name__ == "__main__":
    main()
