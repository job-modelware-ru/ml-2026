"""Download, normalize and audit the frozen model-versus-market odds."""
from __future__ import annotations

import hashlib
import io
import json
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from experiment import ROOT


DOWNLOAD_DATE = "2026-10-25"
SOURCE_ROOT = "https://www.football-data.co.uk/mmz4281"
SEASONS = {
    "2022-2023": "2223",
    "2023-2024": "2324",
    "2024-2025": "2425",
}
LEAGUES = {
    "epl": {"code": "E0", "expected": 380},
    "bundesliga": {"code": "D1", "expected": 306},
    "laliga": {"code": "SP1", "expected": 380},
}
ALIASES = {
    "epl": {
        "Ipswich": "Ipswich Town",
        "Leeds": "Leeds United",
        "Leicester": "Leicester City",
        "Luton": "Luton Town",
        "Man City": "Manchester City",
        "Man United": "Manchester Utd",
        "Newcastle": "Newcastle Utd",
        "Nott'm Forest": "Nott'ham Forest",
        "Sheffield United": "Sheffield Utd",
    },
    "bundesliga": {
        "Darmstadt": "Darmstadt 98",
        "Ein Frankfurt": "Eint Frankfurt",
        "FC Koln": "Köln",
        "Hertha": "Hertha BSC",
        "M'gladbach": "Gladbach",
        "Mainz": "Mainz 05",
        "St Pauli": "St. Pauli",
    },
    "laliga": {
        "Alaves": "Alavés",
        "Almeria": "Almería",
        "Ath Bilbao": "Athletic Club",
        "Ath Madrid": "Atlético Madrid",
        "Cadiz": "Cádiz",
        "Celta": "Celta Vigo",
        "Espanol": "Espanyol",
        "Leganes": "Leganés",
        "Sociedad": "Real Sociedad",
        "Vallecano": "Rayo Vallecano",
    },
}
SOURCE_COLUMNS = {
    "B365H": "early_odds_H",
    "B365D": "early_odds_D",
    "B365A": "early_odds_A",
    "B365CH": "closing_odds_H",
    "B365CD": "closing_odds_D",
    "B365CA": "closing_odds_A",
    "AvgCH": "closing_avg_odds_H",
    "AvgCD": "closing_avg_odds_D",
    "AvgCA": "closing_avg_odds_A",
}
KEYS = ["league", "season", "date", "home", "away"]


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def download(url: str, attempts: int = 3) -> bytes:
    request = Request(url, headers={"User-Agent": "football-ml-research/1.3"})
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=30) as response:
                return response.read()
        except Exception as error:  # pragma: no cover - depends on the network
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(1)
    assert last_error is not None
    raise last_error


def parse_csv(content: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")


def normalize_odds(raw: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    required = {
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        *SOURCE_COLUMNS,
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"{league} {season}: missing columns {missing}")

    dates = pd.to_datetime(raw["Date"], format="%d/%m/%Y", errors="coerce")
    numeric_columns = ["FTHG", "FTAG", *SOURCE_COLUMNS]
    numeric = raw[numeric_columns].apply(pd.to_numeric, errors="coerce")
    frame = pd.DataFrame(
        {
            "league": league,
            "season": season,
            "date": dates.dt.strftime("%Y-%m-%d"),
            "home": raw["HomeTeam"].astype("string").str.strip(),
            "away": raw["AwayTeam"].astype("string").str.strip(),
            "source_home_goals": numeric["FTHG"],
            "source_away_goals": numeric["FTAG"],
            "source_target": raw["FTR"].astype("string").str.strip(),
            **{
                normalized: numeric[source]
                for source, normalized in SOURCE_COLUMNS.items()
            },
        }
    )
    frame["home"] = frame["home"].replace(ALIASES[league])
    frame["away"] = frame["away"].replace(ALIASES[league])

    if frame.isna().any().any():
        missing_counts = frame.isna().sum()
        missing_counts = missing_counts[missing_counts > 0].to_dict()
        raise ValueError(f"{league} {season}: incomplete source values {missing_counts}")
    frame[["source_home_goals", "source_away_goals"]] = frame[
        ["source_home_goals", "source_away_goals"]
    ].astype(int)
    odds_columns = list(SOURCE_COLUMNS.values())
    if not np.isfinite(frame[odds_columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{league} {season}: non-finite odds")
    if (frame[odds_columns] <= 1).any().any():
        raise ValueError(f"{league} {season}: decimal odds must exceed one")
    if not frame["source_target"].isin(["H", "D", "A"]).all():
        raise ValueError(f"{league} {season}: invalid full-time outcome")
    calculated = np.where(
        frame["source_home_goals"] > frame["source_away_goals"],
        "H",
        np.where(
            frame["source_home_goals"] == frame["source_away_goals"], "D", "A"
        ),
    )
    if not np.array_equal(calculated, frame["source_target"].to_numpy()):
        raise ValueError(f"{league} {season}: score and FTR disagree")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{league} {season}: duplicate fixture")
    if (frame["home"] == frame["away"]).any():
        raise ValueError(f"{league} {season}: team plays itself")
    return frame.sort_values(KEYS).reset_index(drop=True)


def prediction_fixtures() -> pd.DataFrame:
    predictions = pd.read_csv(ROOT / "results/enriched_features/predictions.csv")
    fixtures = predictions[predictions["model"] == "full"][KEYS + ["target"]].copy()
    if len(fixtures) != 3198 or fixtures.duplicated(KEYS).any():
        raise ValueError("Frozen prediction fixture set is not the expected 3,198 matches")
    return fixtures.sort_values(KEYS).reset_index(drop=True)


def project_scores() -> pd.DataFrame:
    scores = pd.read_csv(ROOT / "data/enriched_matches.csv")
    scores = scores[scores["season"].isin(SEASONS)][
        KEYS + ["home_goals", "away_goals"]
    ].copy()
    if len(scores) != 3198 or scores.duplicated(KEYS).any():
        raise ValueError("Project score set is not the expected 3,198 matches")
    return scores.sort_values(KEYS).reset_index(drop=True)


def audit_against_project(market: pd.DataFrame) -> dict[str, object]:
    reference = prediction_fixtures().merge(project_scores(), on=KEYS, validate="one_to_one")
    compared = reference.merge(
        market,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = int((compared["_merge"] != "both").sum())
    matched = compared["_merge"] == "both"
    target_mismatches = int(
        (matched & (compared["target"] != compared["source_target"])).sum()
    )
    score_mismatches = int(
        (
            matched
            & (
                (compared["home_goals"] != compared["source_home_goals"])
                | (compared["away_goals"] != compared["source_away_goals"])
            )
        ).sum()
    )
    if unmatched or target_mismatches or score_mismatches or len(compared) != 3198:
        raise ValueError(
            "Market fixture audit failed: "
            f"rows={len(compared)}, unmatched={unmatched}, "
            f"target_mismatches={target_mismatches}, score_mismatches={score_mismatches}"
        )
    return {
        "project_rows": len(reference),
        "source_rows": len(market),
        "matched_rows": int(matched.sum()),
        "unmatched_rows": unmatched,
        "target_mismatches": target_mismatches,
        "score_mismatches": score_mismatches,
        "complete_required_odds_rows": int(
            market[list(SOURCE_COLUMNS.values())].notna().all(axis=1).sum()
        ),
        "status": "exact_match",
    }


def main() -> None:
    tables: list[pd.DataFrame] = []
    source_files: list[dict[str, object]] = []
    for league, league_config in LEAGUES.items():
        for season, source_season in SEASONS.items():
            url = f"{SOURCE_ROOT}/{source_season}/{league_config['code']}.csv"
            content = download(url)
            normalized = normalize_odds(parse_csv(content), league, season)
            expected = int(league_config["expected"])
            if len(normalized) != expected:
                raise ValueError(
                    f"{league} {season}: expected {expected} rows, got {len(normalized)}"
                )
            tables.append(normalized)
            source_files.append(
                {
                    "league": league,
                    "season": season,
                    "url": url,
                    "sha256": sha256_bytes(content),
                    "raw_rows": len(normalized),
                    "accepted_rows": len(normalized),
                }
            )

    combined = pd.concat(tables, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    audit = audit_against_project(combined)
    output = ROOT / "data/market_odds.csv"
    combined.to_csv(output, index=False)
    manifest = {
        "protocol": "1.3",
        "download_date": DOWNLOAD_DATE,
        "source": "Football-Data.co.uk",
        "source_documentation": "https://www.football-data.co.uk/notes.txt",
        "source_files": source_files,
        "fixture_audit": audit,
        "aliases": ALIASES,
        "normalized_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "normalized_rows": len(combined),
        "league_rows": combined.groupby("league").size().to_dict(),
        "season_rows": combined.groupby("season").size().to_dict(),
        "transaction_odds": ["B365H", "B365D", "B365A"],
        "closing_market_benchmark": ["AvgCH", "AvgCD", "AvgCA"],
        "same_book_clv": ["B365CH", "B365CD", "B365CA"],
        "checks": [
            "all 3,198 frozen prediction fixtures matched exactly",
            "full-time outcomes and scores match project data",
            "all nine required decimal odds are finite and above one",
            "no duplicate fixtures",
            "explicit league-specific team aliases only",
        ],
        "license_note": (
            "Football-Data data used for a non-commercial individual university study; "
            "see the source site for current usage terms."
        ),
    }
    (ROOT / "data/market_odds_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
