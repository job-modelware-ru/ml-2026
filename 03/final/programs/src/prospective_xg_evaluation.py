"""Locked prospective evaluation for post-2026-10-18 football matches."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import recall_score

from advanced_experiment import probabilities, reliability
from draw_experiment import decisions, evaluate
from enriched_features_experiment import (
    GROUPS,
    all_league_features,
    file_sha256,
    load_enriched,
    new_classifier,
)
from experiment import CLASSES, ROOT


PROTOCOL_COMMIT = "6b1cc75d88151bad3050ad7c7569e9f92b3fb6da"
LOCK_PATH = ROOT / "docs/prospective_xg_lock.json"
CONFIG = {
    "protocol": "1.0",
    "evaluation_season": "2026-2027",
    "evaluation_start": "2026-10-19",
    "train_through_season": "2025-2026",
    "added_seasons": ["2025-2026", "2026-2027"],
    "leagues": ["epl", "bundesliga", "laliga"],
    "expected_matches": {"epl": 380, "bundesliga": 306, "laliga": 380},
    "expected_teams": {"epl": 20, "bundesliga": 18, "laliga": 20},
    "minimum_xg_coverage": 0.995,
    "C": 0.1,
    "max_iter": 2000,
    "models": ["baseline", "full"],
    "bootstrap_repeats": 5000,
    "seed": 42,
    "calibration_bins": 10,
}
REQUIRED_COLUMNS = [
    "league",
    "season",
    "date",
    "home",
    "away",
    "home_goals",
    "away_goals",
    "home_xg",
    "away_xg",
]


def verify_lock(lock_path: Path = LOCK_PATH) -> dict:
    if not lock_path.exists():
        raise RuntimeError(f"Prospective lock is missing: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    problems = []
    if lock.get("protocol_commit") != PROTOCOL_COMMIT:
        problems.append("protocol commit")
    if lock.get("config") != CONFIG:
        problems.append("configuration")
    locked_files = lock.get("files", {})
    if not isinstance(locked_files, dict) or not locked_files:
        problems.append("locked file list")
    for relative, expected in locked_files.items():
        path = ROOT / relative
        if not path.exists() or file_sha256(path) != expected:
            problems.append(relative)
    if problems:
        raise RuntimeError(
            "Prospective lock mismatch; official evaluation is disabled: "
            + ", ".join(problems)
        )
    return lock


def _season_bounds(season: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start, end = map(int, season.split("-"))
    if end != start + 1:
        raise ValueError(f"Invalid season label: {season}")
    return pd.Timestamp(start, 7, 1), pd.Timestamp(end, 6, 30)


def audit_future_data(
    frame: pd.DataFrame,
    *,
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    expected_matches: dict[str, int] | None = None,
    expected_teams: dict[str, int] | None = None,
    minimum_xg_coverage: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    leagues = CONFIG["leagues"] if leagues is None else leagues
    seasons = CONFIG["added_seasons"] if seasons is None else seasons
    expected_matches = CONFIG["expected_matches"] if expected_matches is None else expected_matches
    expected_teams = CONFIG["expected_teams"] if expected_teams is None else expected_teams
    minimum_xg_coverage = (
        CONFIG["minimum_xg_coverage"]
        if minimum_xg_coverage is None
        else minimum_xg_coverage
    )
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing prospective columns: {missing}")
    data = frame[REQUIRED_COLUMNS].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for column in ["home_goals", "away_goals", "home_xg", "away_xg"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    required_values = [
        "league", "season", "date", "home", "away", "home_goals", "away_goals"
    ]
    if data[required_values].isna().any().any():
        raise ValueError("Prospective fixtures contain missing required values")
    if set(data["league"]) != set(leagues):
        raise ValueError(f"Expected leagues {leagues}, got {sorted(data['league'].unique())}")
    if set(data["season"]) != set(seasons):
        raise ValueError(f"Expected seasons {seasons}, got {sorted(data['season'].unique())}")
    if data.duplicated(["league", "season", "home", "away"]).any():
        raise ValueError("Duplicate directed fixture in prospective data")
    if (data["home"] == data["away"]).any():
        raise ValueError("A team cannot play itself")
    goals = data[["home_goals", "away_goals"]].to_numpy(dtype=float)
    if (goals < 0).any() or not np.allclose(goals, np.round(goals)):
        raise ValueError("Goals must be nonnegative integers")
    complete_xg = data[["home_xg", "away_xg"]].notna().all(axis=1)
    if (data.loc[complete_xg, ["home_xg", "away_xg"]] < 0).any().any():
        raise ValueError("xG must be nonnegative")

    audit_rows = []
    for league in leagues:
        for season in seasons:
            group = data[(data["league"] == league) & (data["season"] == season)]
            if len(group) != expected_matches[league]:
                raise ValueError(
                    f"{league} {season}: expected {expected_matches[league]} matches, got {len(group)}"
                )
            teams = sorted(set(group["home"]) | set(group["away"]))
            if len(teams) != expected_teams[league]:
                raise ValueError(
                    f"{league} {season}: expected {expected_teams[league]} teams, got {len(teams)}"
                )
            directed = set(zip(group["home"], group["away"]))
            full_round_robin = {(home, away) for home in teams for away in teams if home != away}
            if directed != full_round_robin:
                raise ValueError(f"{league} {season}: schedule is not a complete double round-robin")
            lower, upper = _season_bounds(season)
            if group["date"].min() < lower or group["date"].max() > upper:
                raise ValueError(f"{league} {season}: fixture date lies outside season bounds")
            coverage = float(group[["home_xg", "away_xg"]].notna().all(axis=1).mean())
            if coverage < minimum_xg_coverage:
                raise ValueError(
                    f"{league} {season}: xG coverage {coverage:.4%} is below {minimum_xg_coverage:.2%}"
                )
            audit_rows.append(
                {
                    "league": league,
                    "season": season,
                    "matches": len(group),
                    "teams": len(teams),
                    "date_min": str(group["date"].min().date()),
                    "date_max": str(group["date"].max().date()),
                    "xg_complete": int(group[["home_xg", "away_xg"]].notna().all(axis=1).sum()),
                    "xg_missing": int(group[["home_xg", "away_xg"]].isna().any(axis=1).sum()),
                    "xg_coverage": coverage,
                }
            )
    for league in leagues:
        previous = data[(data["league"] == league) & (data["season"] == seasons[0])]
        evaluation = data[(data["league"] == league) & (data["season"] == seasons[1])]
        if not previous["date"].max() < evaluation["date"].min():
            raise ValueError(f"{league}: added seasons overlap")
    start = pd.Timestamp(CONFIG["evaluation_start"])
    evaluation = data[data["season"] == CONFIG["evaluation_season"]]
    if evaluation[evaluation["date"] < start].empty:
        raise ValueError("Evaluation season has no pre-lock warm-up fixtures")
    if evaluation[evaluation["date"] >= start].empty:
        raise ValueError("Evaluation season has no post-lock fixtures")
    data["home_goals"] = data["home_goals"].astype(int)
    data["away_goals"] = data["away_goals"].astype(int)
    data["target"] = np.where(
        data["home_goals"] > data["away_goals"],
        "H",
        np.where(data["home_goals"] == data["away_goals"], "D", "A"),
    )
    audit = {
        "status": "eligible",
        "rows": len(data),
        "league_seasons": audit_rows,
        "post_lock_rows": int((evaluation["date"] >= start).sum()),
        "checks": [
            "required schema and values",
            "fixed leagues, seasons, match counts and team counts",
            "complete directed double round-robin",
            "season date bounds and chronological separation",
            "minimum xG coverage without goal-based imputation",
            "pre-lock warm-up and post-lock evaluation both present",
        ],
    }
    return data.sort_values(["league", "date", "home", "away"]).reset_index(drop=True), audit


def load_and_audit(evaluation_file: Path, manifest_file: Path) -> tuple[pd.DataFrame, dict, dict]:
    if not evaluation_file.exists():
        raise FileNotFoundError(
            f"Future data are not available yet: {evaluation_file}. Do not substitute another period."
        )
    if not manifest_file.exists():
        raise FileNotFoundError(f"Prospective data manifest is missing: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    expected_hash = manifest.get("normalized_sha256")
    actual_hash = file_sha256(evaluation_file)
    if expected_hash != actual_hash:
        raise ValueError("Prospective CSV does not match its manifest SHA-256")
    if not manifest.get("season_complete"):
        raise ValueError("Manifest does not declare the evaluation season complete")
    source_files = manifest.get("source_files", [])
    if not source_files or any("sha256" not in item for item in source_files):
        raise ValueError("Manifest must record source files and their SHA-256 values")
    data, audit = audit_future_data(pd.read_csv(evaluation_file))
    return data, audit, manifest


def combine_with_history(future: pd.DataFrame) -> pd.DataFrame:
    historical = load_enriched(ROOT / "data/enriched_matches.csv")
    keys = ["league", "season", "home", "away"]
    overlap = historical[keys].merge(future[keys], on=keys, how="inner")
    if not overlap.empty:
        raise ValueError("Prospective data overlap the frozen historical table")
    columns = REQUIRED_COLUMNS + ["target"]
    combined = pd.concat([historical[columns], future[columns]], ignore_index=True)
    return combined.sort_values(["league", "date", "home", "away"]).reset_index(drop=True)


def prospective_split(features: pd.DataFrame, league: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    league_data = features[features["league"] == league]
    start = pd.Timestamp(CONFIG["evaluation_start"])
    train = league_data[league_data["season"] <= CONFIG["train_through_season"]]
    warmup = league_data[
        (league_data["season"] == CONFIG["evaluation_season"])
        & (league_data["date"] < start)
    ]
    test = league_data[
        (league_data["season"] == CONFIG["evaluation_season"])
        & (league_data["date"] >= start)
    ]
    if train.empty or warmup.empty or test.empty:
        raise ValueError(f"{league}: train, warm-up and test must all be nonempty")
    if not train["date"].max() < warmup["date"].min():
        raise ValueError(f"{league}: training reaches the evaluation season")
    if not warmup["date"].max() < test["date"].min():
        raise ValueError(f"{league}: warm-up reaches the locked evaluation period")
    return train, warmup, test


def paired_comparison(
    predictions: pd.DataFrame,
    repeats: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    repeats = CONFIG["bootstrap_repeats"] if repeats is None else repeats
    seed = CONFIG["seed"] if seed is None else seed
    keys = ["league", "season", "date", "home", "away", "target"]
    observed = {}
    samples = {league: [] for league in CONFIG["leagues"]}
    prepared = {}
    for league in CONFIG["leagues"]:
        part = predictions[predictions["league"] == league]
        indexed = {
            model: group.set_index(keys).sort_index()
            for model, group in part.groupby("model")
        }
        baseline = indexed["baseline"]
        full = indexed["full"].reindex(baseline.index)
        if full[CLASSES].isna().any().any():
            raise ValueError(f"{league}: full predictions do not align with baseline")
        target = np.array(
            [CLASSES.index(value) for value in baseline.index.get_level_values("target")]
        )
        baseline_p = baseline[CLASSES].to_numpy()
        full_p = full[CLASSES].to_numpy()
        delta = -np.log(full_p[np.arange(len(target)), target]) + np.log(
            baseline_p[np.arange(len(target)), target]
        )
        weeks = pd.to_datetime(baseline.index.get_level_values("date")).to_period("W").astype(str)
        blocks = [np.flatnonzero(weeks == week) for week in sorted(set(weeks))]
        if not blocks:
            raise ValueError(f"{league}: no bootstrap weeks")
        observed[league] = float(delta.mean())
        prepared[league] = (delta, blocks)
    rng = np.random.default_rng(seed)
    aggregate_samples = []
    for _ in range(repeats):
        values = []
        for league in CONFIG["leagues"]:
            delta, blocks = prepared[league]
            chosen = rng.integers(0, len(blocks), len(blocks))
            selected = np.concatenate([blocks[index] for index in chosen])
            value = float(delta[selected].mean())
            samples[league].append(value)
            values.append(value)
        aggregate_samples.append(float(np.mean(values)))
    rows = []
    for league in CONFIG["leagues"]:
        low, high = np.quantile(samples[league], [0.025, 0.975])
        rows.append(
            {
                "scope": league,
                "candidate": "full",
                "reference": "baseline",
                "metric": "log_loss",
                "delta": observed[league],
                "ci95_low": float(low),
                "ci95_high": float(high),
                "n_matches": int(
                    (predictions["league"].eq(league) & predictions["model"].eq("baseline")).sum()
                ),
                "primary": False,
                "hypothesis_supported": False,
            }
        )
    point = float(np.mean(list(observed.values())))
    low, high = np.quantile(aggregate_samples, [0.025, 0.975])
    rows.append(
        {
            "scope": "equal_weight_leagues",
            "candidate": "full",
            "reference": "baseline",
            "metric": "log_loss",
            "delta": point,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "n_matches": int(len(predictions[predictions["model"] == "baseline"])),
            "primary": True,
            "hypothesis_supported": bool(point < 0 and high < 0),
        }
    )
    return pd.DataFrame(rows)


def descriptive_strata(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = ["league", "season", "date", "home", "away", "target"]
    baseline = predictions[predictions["model"] == "baseline"].set_index(keys).sort_index()
    full = predictions[predictions["model"] == "full"].set_index(keys).sort_index().reindex(baseline.index)
    target = np.array([CLASSES.index(value) for value in baseline.index.get_level_values("target")])
    delta = -np.log(full[CLASSES].to_numpy()[np.arange(len(target)), target]) + np.log(
        baseline[CLASSES].to_numpy()[np.arange(len(target)), target]
    )
    values = full.copy()
    values["delta"] = delta
    dates = pd.to_datetime(values.index.get_level_values("date"))
    values["month"] = dates.strftime("%Y-%m")
    values["promoted"] = np.where(
        (values["home_promoted"] == 1) | (values["away_promoted"] == 1),
        "at_least_one",
        "none",
    )
    values["xg_depth"] = pd.cut(
        values["xg_history_min"], [-1, 2, 4, 5], labels=["0-2", "3-4", "5"]
    ).astype(str)
    rows = []
    for name, column in [("month", "month"), ("promoted_team", "promoted"), ("xg_depth", "xg_depth")]:
        for value, group in values.groupby(column, observed=True):
            rows.append(
                {
                    "candidate": "full",
                    "reference": "baseline",
                    "stratum": name,
                    "value": value,
                    "n_matches": len(group),
                    "delta_log_loss": float(group["delta"].mean()),
                }
            )
    return pd.DataFrame(rows)


def evaluate_locked(combined: pd.DataFrame):
    features = all_league_features(combined)
    metrics_rows = []
    prediction_rows = []
    split_rows = []
    for league in CONFIG["leagues"]:
        train, warmup, test = prospective_split(features, league)
        split_rows.append(
            {
                "league": league,
                "train_through_season": CONFIG["train_through_season"],
                "evaluation_season": CONFIG["evaluation_season"],
                "evaluation_start": CONFIG["evaluation_start"],
                "n_train": len(train),
                "n_warmup": len(warmup),
                "n_test": len(test),
                "train_max_date": str(train["date"].max().date()),
                "warmup_min_date": str(warmup["date"].min().date()),
                "warmup_max_date": str(warmup["date"].max().date()),
                "test_min_date": str(test["date"].min().date()),
                "test_max_date": str(test["date"].max().date()),
            }
        )
        for model_name in CONFIG["models"]:
            columns = GROUPS[model_name]
            model = new_classifier(CONFIG["C"]).fit(train[columns], train["target"])
            predicted = probabilities(model, test[columns])
            if not np.isfinite(predicted).all() or (predicted <= 0).any():
                raise ValueError("Invalid prospective probabilities")
            if not np.allclose(predicted.sum(axis=1), 1):
                raise ValueError("Prospective probabilities do not sum to one")
            action = decisions(predicted)
            _, ece = reliability(test["target"], predicted, CONFIG["calibration_bins"])
            recall = recall_score(test["target"], action, labels=CLASSES, average=None, zero_division=0)
            metrics_rows.append(
                {
                    "league": league,
                    "season": CONFIG["evaluation_season"],
                    "evaluation_start": CONFIG["evaluation_start"],
                    "model": model_name,
                    "C": CONFIG["C"],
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
                        "season": CONFIG["evaluation_season"],
                        "date": str(match.date.date()),
                        "home": match.home,
                        "away": match.away,
                        "target": match.target,
                        "model": model_name,
                        "decision": choice,
                        "xg_history_min": match.xg_history_min,
                        "home_promoted": match.home_promoted,
                        "away_promoted": match.away_promoted,
                        **dict(zip(CLASSES, map(float, probability))),
                    }
                )
    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.DataFrame(prediction_rows)
    splits = pd.DataFrame(split_rows)
    comparison = paired_comparison(predictions)
    strata = descriptive_strata(predictions)
    return metrics, predictions, splits, comparison, strata


def write_results(
    output: Path,
    evaluation_file: Path,
    manifest_file: Path,
    audit: dict,
    manifest: dict,
    lock: dict,
    frames,
) -> None:
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite prospective results: {output}. Preserve the first official run."
        )
    staging = output.with_name(f"{output.name}.staging")
    if staging.exists():
        raise FileExistsError(
            f"A previous staging directory requires inspection before another run: {staging}"
        )
    metrics, predictions, splits, comparison, strata = frames
    staging.mkdir(parents=True)
    metrics.to_csv(staging / "metrics.csv", index=False)
    predictions.to_csv(staging / "predictions.csv", index=False)
    splits.to_csv(staging / "splits.csv", index=False)
    comparison.to_csv(staging / "comparison.csv", index=False)
    strata.to_csv(staging / "strata.csv", index=False)
    primary = comparison[comparison["primary"]].iloc[0]
    run = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "lock_sha256": file_sha256(LOCK_PATH),
        "config": CONFIG,
        "audit": audit,
        "evaluation_fixtures": int(len(predictions[predictions["model"] == "baseline"])),
        "prediction_rows": len(predictions),
        "evaluations": len(metrics),
        "primary_result": {
            "delta_log_loss_full_minus_baseline": float(primary["delta"]),
            "ci95_low": float(primary["ci95_low"]),
            "ci95_high": float(primary["ci95_high"]),
            "hypothesis_supported": bool(primary["hypothesis_supported"]),
        },
        "provenance": {
            "evaluation_csv": str(evaluation_file.relative_to(ROOT)),
            "evaluation_csv_sha256": file_sha256(evaluation_file),
            "manifest": str(manifest_file.relative_to(ROOT)),
            "manifest_sha256": file_sha256(manifest_file),
            "source_files": manifest["source_files"],
            "locked_files": lock["files"],
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": sklearn.__version__,
            },
        },
        "limitations": [
            "Only matches on or after 2026-10-19 are prospective; earlier 2026/27 matches are feature warm-up.",
            "xG comparability depends on the future provider and source stability.",
            "Schedule features exclude cups and continental competitions.",
            "Weekly bootstrap does not capture all team-level dependence.",
        ],
    }
    (staging / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = CONFIG["leagues"] + ["equal_weight_leagues"]
    compared = comparison.set_index("scope").loc[order]
    positions = np.arange(len(compared))
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.errorbar(
        compared["delta"],
        positions,
        xerr=np.vstack([
            compared["delta"] - compared["ci95_low"],
            compared["ci95_high"] - compared["delta"],
        ]),
        fmt="o",
        capsize=4,
    )
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.set_yticks(positions, ["EPL", "Bundesliga", "La Liga", "Equal-weight primary"])
    axis.invert_yaxis()
    axis.set_xlabel("Delta log loss: full - baseline")
    axis.set_title("Locked prospective evaluation, post-2026-10-18")
    figure.tight_layout()
    figure.savefig(staging / "comparison.png", dpi=160)
    staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evaluation-file",
        type=Path,
        default=ROOT / "data/prospective_2026_27.csv",
    )
    parser.add_argument(
        "--manifest-file",
        type=Path,
        default=ROOT / "data/prospective_2026_27_manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/prospective_2026_27",
    )
    parser.add_argument("--verify-lock-only", action="store_true")
    args = parser.parse_args()
    lock = verify_lock()
    if args.verify_lock_only:
        print(
            json.dumps(
                {
                    "status": "locked",
                    "protocol": CONFIG["protocol"],
                    "protocol_commit": PROTOCOL_COMMIT,
                    "evaluation_start": CONFIG["evaluation_start"],
                    "locked_files": len(lock["files"]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    future, audit, manifest = load_and_audit(args.evaluation_file, args.manifest_file)
    combined = combine_with_history(future)
    frames = evaluate_locked(combined)
    write_results(
        args.output,
        args.evaluation_file,
        args.manifest_file,
        audit,
        manifest,
        lock,
        frames,
    )
    print(frames[3].to_string(index=False))


if __name__ == "__main__":
    main()
