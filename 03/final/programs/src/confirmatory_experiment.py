"""Confirmatory pooled-vs-transfer evaluation on the untouched 2025/26 season."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import log_loss

from advanced_experiment import probabilities, reliability
from draw_experiment import decisions, evaluate
from experiment import CLASSES, FEATURES, ROOT, load_matches, make_features
from transfer_experiment import new_classifier


PROTOCOL_COMMIT = "e3136a1e882a06d4ef9ee5259075af389cd55e47"
CONFIG = {
    "protocol": "0.8",
    "evaluation_season": "2025-2026",
    "validation_season": "2024-2025",
    "C_grid": [0.1, 1.0, 10.0],
    "features": FEATURES,
    "models": ["transfer_form", "pooled_form"],
    "leagues": ["bundesliga", "laliga"],
    "bootstrap_repeats": 5000,
    "seed": 42,
    "league_weight": 0.5,
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_features() -> pd.DataFrame:
    source, _ = load_matches(ROOT / "data/matches.csv")
    source["season"] = source["season"].str.replace("epl_", "", regex=False)
    return make_features(source)


def target_features(league: str) -> pd.DataFrame:
    historical = pd.read_csv(ROOT / "data/league_matches.csv", parse_dates=["date"])
    confirmatory = pd.read_csv(ROOT / "data/confirmatory_matches.csv", parse_dates=["date"])
    raw = pd.concat(
        [historical[historical["league"] == league], confirmatory[confirmatory["league"] == league]],
        ignore_index=True,
    ).sort_values(["date", "home", "away"]).reset_index(drop=True)
    if raw.duplicated(["season", "home", "away"]).any():
        raise ValueError(f"{league}: duplicate fixture across historical and confirmatory data")
    raw["target"] = np.where(
        raw["home_goals"] > raw["away_goals"],
        "H",
        np.where(raw["home_goals"] == raw["away_goals"], "D", "A"),
    )
    return make_features(raw)


def tune_source_model(source: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    fit = source[source["season"] < CONFIG["validation_season"]]
    validation = source[source["season"] == CONFIG["validation_season"]]
    if not fit["date"].max() < validation["date"].min():
        raise ValueError("Source tuning is not chronological")
    rows = []
    for c in CONFIG["C_grid"]:
        model = new_classifier(c).fit(fit[FEATURES], fit["target"])
        loss = log_loss(
            validation["target"], probabilities(model, validation[FEATURES]), labels=CLASSES
        )
        rows.append(
            {
                "fit_seasons": "2019-2020..2023-2024",
                "validation_season": CONFIG["validation_season"],
                "C": c,
                "validation_log_loss": loss,
                "n_fit": len(fit),
                "n_validation": len(validation),
                "fit_max_date": str(fit["date"].max().date()),
                "validation_min_date": str(validation["date"].min().date()),
                "validation_max_date": str(validation["date"].max().date()),
            }
        )
    tuning = pd.DataFrame(rows)
    selected = min(rows, key=lambda row: (row["validation_log_loss"], row["C"]))
    tuning["selected"] = tuning["C"] == selected["C"]
    return float(selected["C"]), tuning


def paired_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(CONFIG["seed"])
    observed = {}
    samples = {league: [] for league in CONFIG["leagues"]}
    prepared = {}
    keys = ["season", "date", "home", "away", "target"]
    for league in CONFIG["leagues"]:
        league_rows = predictions[predictions["league"] == league]
        indexed = {
            name: part.set_index(keys).sort_index()
            for name, part in league_rows.groupby("model")
        }
        transfer = indexed["transfer_form"]
        pooled = indexed["pooled_form"].reindex(transfer.index)
        if pooled[CLASSES].isna().any().any():
            raise ValueError(f"{league}: models do not cover the same fixtures")
        target = np.array(
            [CLASSES.index(value) for value in transfer.index.get_level_values("target")]
        )
        transfer_p = transfer[CLASSES].to_numpy()
        pooled_p = pooled[CLASSES].to_numpy()
        delta = -np.log(pooled_p[np.arange(len(target)), target]) + np.log(
            transfer_p[np.arange(len(target)), target]
        )
        weeks = pd.to_datetime(transfer.index.get_level_values("date")).to_period("W").astype(str)
        blocks = [np.flatnonzero(weeks == week) for week in sorted(set(weeks))]
        observed[league] = float(delta.mean())
        prepared[league] = (delta, blocks)

    aggregate_samples = []
    for _ in range(CONFIG["bootstrap_repeats"]):
        values = []
        for league in CONFIG["leagues"]:
            delta, blocks = prepared[league]
            selected = rng.integers(0, len(blocks), len(blocks))
            indices = np.concatenate([blocks[index] for index in selected])
            value = float(delta[indices].mean())
            samples[league].append(value)
            values.append(value)
        aggregate_samples.append(float(np.mean(values)))

    rows = []
    for league in CONFIG["leagues"]:
        low, high = np.quantile(samples[league], [0.025, 0.975])
        rows.append(
            {
                "scope": league,
                "candidate": "pooled_form",
                "reference": "transfer_form",
                "metric": "log_loss",
                "delta": observed[league],
                "ci95_low": float(low),
                "ci95_high": float(high),
                "primary": False,
                "hypothesis_supported": False,
            }
        )
    aggregate = float(np.mean(list(observed.values())))
    low, high = np.quantile(aggregate_samples, [0.025, 0.975])
    supported = aggregate < 0 and high < 0
    rows.append(
        {
            "scope": "equal_weight_leagues",
            "candidate": "pooled_form",
            "reference": "transfer_form",
            "metric": "log_loss",
            "delta": aggregate,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "primary": True,
            "hypothesis_supported": bool(supported),
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    output = ROOT / "results/confirmatory_2025_26"
    output.mkdir(parents=True, exist_ok=True)
    source = source_features()
    selected_c, tuning = tune_source_model(source)
    source_train = source[source["season"] <= CONFIG["validation_season"]]
    scores = []
    predictions = []
    splits = []

    for league in CONFIG["leagues"]:
        target = target_features(league)
        local_train = target[target["season"] < CONFIG["evaluation_season"]]
        test = target[target["season"] == CONFIG["evaluation_season"]]
        pooled_train = pd.concat([source_train, local_train], ignore_index=True)
        if not source_train["date"].max() < test["date"].min():
            raise ValueError("Source training reaches the evaluation season")
        if not local_train["date"].max() < test["date"].min():
            raise ValueError("Local training reaches the evaluation season")
        splits.append(
            {
                "league": league,
                "evaluation_season": CONFIG["evaluation_season"],
                "selected_C": selected_c,
                "n_source_train": len(source_train),
                "n_local_train": len(local_train),
                "n_pooled_train": len(pooled_train),
                "n_test": len(test),
                "source_train_max_date": str(source_train["date"].max().date()),
                "local_train_max_date": str(local_train["date"].max().date()),
                "test_min_date": str(test["date"].min().date()),
                "test_max_date": str(test["date"].max().date()),
            }
        )
        for name, train in [
            ("transfer_form", source_train),
            ("pooled_form", pooled_train),
        ]:
            model = new_classifier(selected_c).fit(train[FEATURES], train["target"])
            predicted = probabilities(model, test[FEATURES])
            if not np.isfinite(predicted).all() or (predicted <= 0).any():
                raise ValueError("Invalid predicted probabilities")
            if not np.allclose(predicted.sum(axis=1), 1):
                raise ValueError("Probabilities do not sum to one")
            action = decisions(predicted)
            _, ece = reliability(test["target"], predicted)
            scores.append(
                {
                    "league": league,
                    "season": CONFIG["evaluation_season"],
                    "model": name,
                    "n_train": len(train),
                    "n_test": len(test),
                    "ece_macro": ece,
                    **evaluate(test["target"], predicted, action),
                }
            )
            for row, probability, choice in zip(test.itertuples(), predicted, action):
                predictions.append(
                    {
                        "league": league,
                        "season": CONFIG["evaluation_season"],
                        "date": str(row.date.date()),
                        "home": row.home,
                        "away": row.away,
                        "target": row.target,
                        "model": name,
                        "decision": choice,
                        **dict(zip(CLASSES, map(float, probability))),
                    }
                )

    metrics = pd.DataFrame(scores)
    prediction_frame = pd.DataFrame(predictions)
    comparison = paired_comparison(prediction_frame)
    tuning.to_csv(output / "tuning.csv", index=False)
    pd.DataFrame(splits).to_csv(output / "splits.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    prediction_frame.to_csv(output / "predictions.csv", index=False)
    comparison.to_csv(output / "comparison.csv", index=False)

    manifest = json.loads(
        (ROOT / "data/confirmatory_manifest.json").read_text(encoding="utf-8")
    )
    inputs = [
        "data/matches.csv",
        "data/league_matches.csv",
        "data/confirmatory_matches.csv",
        "data/confirmatory_manifest.json",
        "docs/confirmatory_2025_26_protocol.md",
        "src/experiment.py",
        "src/transfer_experiment.py",
        "src/import_confirmatory_data.py",
        "src/confirmatory_experiment.py",
    ]
    primary = comparison[comparison["primary"]].iloc[0]
    metadata = {
        "protocol": CONFIG["protocol"],
        "protocol_commit": PROTOCOL_COMMIT,
        "run_date": "2026-10-18",
        "config": CONFIG,
        "selected_C": selected_c,
        "evaluation_fixtures": int(sum(row["n_test"] for row in splits)),
        "evaluations": len(metrics),
        "prediction_rows": len(prediction_frame),
        "primary_result": {
            "delta_log_loss_pooled_minus_transfer": float(primary["delta"]),
            "ci95_low": float(primary["ci95_low"]),
            "ci95_high": float(primary["ci95_high"]),
            "hypothesis_supported": bool(primary["hypothesis_supported"]),
        },
        "provenance": {
            "inputs": {name: file_sha256(ROOT / name) for name in inputs},
            "source_files": manifest["source_files"],
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": sklearn.__version__,
            },
        },
        "limitations": [
            "The evaluation source differs from the historical source; exact 2024/25 overlap was required.",
            "Only two target leagues are evaluated.",
            "Weekly bootstrap does not capture all team and temporal dependence.",
            "Target features update from earlier completed matches within the evaluation season.",
            "The 2025/26 season becomes explored after this first run.",
        ],
    }
    (output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    positions = np.arange(len(CONFIG["leagues"]))
    for name in ["transfer_form", "pooled_form"]:
        values = [
            float(metrics[(metrics["league"] == league) & (metrics["model"] == name)].iloc[0]["log_loss"])
            for league in CONFIG["leagues"]
        ]
        axes[0].plot(positions, values, "o-", label=name)
        for position, value in zip(positions, values):
            axes[0].annotate(f"{value:.4f}", (position, value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    axes[0].set_xticks(positions, ["Bundesliga", "La Liga"])
    axes[0].set_ylabel("Log loss (lower is better)")
    axes[0].set_title("Absolute quality")
    axes[0].legend(fontsize=8)

    order = ["bundesliga", "laliga", "equal_weight_leagues"]
    compared = comparison.set_index("scope").loc[order]
    y = np.arange(len(order))
    axes[1].errorbar(
        compared["delta"],
        y,
        xerr=np.vstack(
            [
                compared["delta"] - compared["ci95_low"],
                compared["ci95_high"] - compared["delta"],
            ]
        ),
        fmt="o",
        capsize=4,
    )
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_yticks(y, ["Bundesliga", "La Liga", "Equal-weight primary"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Δ log loss: pooled − transfer")
    axes[1].set_title("Weekly bootstrap intervals")
    figure.suptitle("Confirmatory evaluation: 2025/26")
    figure.tight_layout()
    figure.savefig(output / "comparison.png", dpi=160)

    print(metrics[["league", "model", "log_loss", "brier", "ece_macro", "accuracy", "macro_f1", "recall_D"]].to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
