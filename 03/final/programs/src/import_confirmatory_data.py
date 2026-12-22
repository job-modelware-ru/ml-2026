"""Download and audit the untouched 2025/26 confirmatory fixtures."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from experiment import ROOT


DOWNLOAD_DATE = "2026-10-18"
SOURCE_ROOT = "https://www.football-data.co.uk/mmz4281"
LEAGUES = {
    "bundesliga": {"code": "D1", "expected": 306},
    "laliga": {"code": "SP1", "expected": 380},
}
ALIASES = {
    "bundesliga": {
        "Ein Frankfurt": "Eint Frankfurt",
        "FC Koln": "Köln",
        "M'gladbach": "Gladbach",
        "Mainz": "Mainz 05",
        "St Pauli": "St. Pauli",
    },
    "laliga": {
        "Alaves": "Alavés",
        "Ath Bilbao": "Athletic Club",
        "Ath Madrid": "Atlético Madrid",
        "Celta": "Celta Vigo",
        "Espanol": "Espanyol",
        "Leganes": "Leganés",
        "Sociedad": "Real Sociedad",
        "Vallecano": "Rayo Vallecano",
    },
}


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "football-ml-research/0.8"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def normalize_football_data(raw: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing source columns: {missing}")
    dates = pd.to_datetime(raw["Date"], format="%d/%m/%Y", errors="coerce")
    home_goals = pd.to_numeric(raw["FTHG"], errors="coerce")
    away_goals = pd.to_numeric(raw["FTAG"], errors="coerce")
    valid = (
        dates.notna()
        & raw["HomeTeam"].notna()
        & raw["AwayTeam"].notna()
        & home_goals.notna()
        & away_goals.notna()
    )
    frame = pd.DataFrame(
        {
            "league": league,
            "season": season,
            "date": dates[valid].dt.strftime("%Y-%m-%d"),
            "home": raw.loc[valid, "HomeTeam"].astype(str).str.strip(),
            "away": raw.loc[valid, "AwayTeam"].astype(str).str.strip(),
            "home_goals": home_goals[valid].astype(int),
            "away_goals": away_goals[valid].astype(int),
        }
    )
    aliases = ALIASES[league]
    frame["home"] = frame["home"].replace(aliases)
    frame["away"] = frame["away"].replace(aliases)
    if len(frame) != len(raw):
        raise ValueError(f"{league} {season}: incomplete or invalid rows")
    if (frame[["home_goals", "away_goals"]] < 0).any().any():
        raise ValueError("Negative score")
    if frame.duplicated(["season", "home", "away"]).any():
        raise ValueError("Duplicate fixture")
    if (frame["home"] == frame["away"]).any():
        raise ValueError("Team plays itself")
    if (frame[["home", "away"]] == "").any().any():
        raise ValueError("Empty team")
    return frame.sort_values(["date", "home", "away"]).reset_index(drop=True)


def audit_overlap(reference: pd.DataFrame, candidate: pd.DataFrame, league: str) -> dict:
    columns = ["date", "home", "away", "home_goals", "away_goals"]
    expected = reference[
        (reference["league"] == league) & (reference["season"] == "2024-2025")
    ][columns].copy()
    expected["date"] = pd.to_datetime(expected["date"]).dt.strftime("%Y-%m-%d")
    observed = candidate[columns].copy()
    expected = expected.sort_values(columns[:3]).reset_index(drop=True)
    observed = observed.sort_values(columns[:3]).reset_index(drop=True)
    if len(expected) != len(observed):
        raise ValueError(
            f"{league} overlap row count differs: {len(expected)} != {len(observed)}"
        )
    merged = expected.merge(observed, on=columns[:3], how="outer", suffixes=("_project", "_source"), indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    score_mismatches = int(
        (
            (merged["_merge"] == "both")
            & (
                (merged["home_goals_project"] != merged["home_goals_source"])
                | (merged["away_goals_project"] != merged["away_goals_source"])
            )
        ).sum()
    )
    if missing or score_mismatches:
        raise ValueError(
            f"{league} overlap failed: unmatched={missing}, score_mismatches={score_mismatches}"
        )
    return {
        "league": league,
        "season": "2024-2025",
        "project_rows": len(expected),
        "source_rows": len(observed),
        "matched_rows": len(expected),
        "unmatched_rows": missing,
        "score_mismatches": score_mismatches,
        "status": "exact_match",
    }


def parse_csv(content: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")


def main() -> None:
    reference = pd.read_csv(ROOT / "data/league_matches.csv")
    source_files = []
    overlap = []

    # The known 2024/25 overlap must pass before any 2025/26 file is downloaded.
    for league, config in LEAGUES.items():
        url = f"{SOURCE_ROOT}/2425/{config['code']}.csv"
        content = download(url)
        candidate = normalize_football_data(parse_csv(content), league, "2024-2025")
        overlap.append(audit_overlap(reference, candidate, league))
        source_files.append(
            {
                "purpose": "overlap_audit",
                "league": league,
                "season": "2024-2025",
                "url": url,
                "sha256": sha256_bytes(content),
                "raw_rows": len(candidate),
                "accepted_rows": len(candidate),
            }
        )

    tables = []
    for league, config in LEAGUES.items():
        url = f"{SOURCE_ROOT}/2526/{config['code']}.csv"
        content = download(url)
        normalized = normalize_football_data(parse_csv(content), league, "2025-2026")
        if len(normalized) != config["expected"]:
            raise ValueError(
                f"{league}: expected {config['expected']} fixtures, got {len(normalized)}"
            )
        if len(set(normalized["home"]) | set(normalized["away"])) != (18 if league == "bundesliga" else 20):
            raise ValueError(f"{league}: unexpected number of teams")
        tables.append(normalized)
        source_files.append(
            {
                "purpose": "confirmatory_evaluation",
                "league": league,
                "season": "2025-2026",
                "url": url,
                "sha256": sha256_bytes(content),
                "raw_rows": len(normalized),
                "accepted_rows": len(normalized),
            }
        )

    output = ROOT / "data/confirmatory_matches.csv"
    combined = pd.concat(tables, ignore_index=True).sort_values(
        ["league", "date", "home", "away"]
    )
    combined.to_csv(output, index=False)
    manifest = {
        "protocol": "0.8",
        "download_date": DOWNLOAD_DATE,
        "source": "Football-Data.co.uk",
        "source_files": source_files,
        "overlap_audit": overlap,
        "aliases": ALIASES,
        "normalized_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "normalized_rows": len(combined),
        "league_rows": combined.groupby("league").size().to_dict(),
        "checks": [
            "exact 2024/25 overlap after team-name normalization",
            "complete dates, teams and full-time scores",
            "expected 2025/26 fixture counts",
            "duplicate fixtures",
            "teams differ and names are nonempty",
            "nonnegative integer scores",
        ],
        "license_note": "The repository is private; confirm source redistribution terms before public release.",
    }
    (ROOT / "data/confirmatory_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
