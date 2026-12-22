"""Import historical FBref xG and verify every fixture against project data."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import ROOT


SOURCE_COMMIT = "1440627367b26450b1049f5a2b4d670c0400249f"
SOURCE_REPOSITORY = "https://github.com/StKekc/sports-stats-analysis"
IMPORT_DATE = "2026-10-18"
LEAGUES = {"epl": 380, "bundesliga": 306, "laliga": 380}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def read_git_file(repository: Path, relative_path: Path) -> bytes:
    process = subprocess.run(
        ["git", "-C", str(repository), "show", f"{SOURCE_COMMIT}:{relative_path.as_posix()}"],
        check=True,
        capture_output=True,
    )
    return process.stdout


def normalize_schedule(raw: pd.DataFrame, league: str, season: str) -> tuple[pd.DataFrame, dict]:
    required = {"date", "home", "away", "score", "xg", "xg_1"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing source columns: {missing}")
    dates = pd.to_datetime(raw["date"], errors="coerce")
    score = raw["score"].astype(str).str.extract(r"^\s*(\d+)\s*[–−-]\s*(\d+)\s*$")
    valid = dates.notna() & score.notna().all(axis=1) & raw["home"].notna() & raw["away"].notna()
    nonleague = pd.Series(False, index=raw.index)
    if league == "bundesliga" and "round" in raw.columns:
        nonleague = valid & (raw["round"] != "Bundesliga")
        valid &= ~nonleague
    frame = pd.DataFrame(
        {
            "league": league,
            "season": season,
            "date": dates[valid].dt.strftime("%Y-%m-%d"),
            "home": raw.loc[valid, "home"].astype(str).str.strip(),
            "away": raw.loc[valid, "away"].astype(str).str.strip(),
            "home_goals": score.loc[valid, 0].astype(int),
            "away_goals": score.loc[valid, 1].astype(int),
            "home_xg": pd.to_numeric(raw.loc[valid, "xg"], errors="coerce"),
            "away_xg": pd.to_numeric(raw.loc[valid, "xg_1"], errors="coerce"),
        }
    )
    if frame.duplicated(["league", "season", "home", "away"]).any():
        raise ValueError(f"{league} {season}: duplicate fixture")
    if (frame["home"] == frame["away"]).any():
        raise ValueError(f"{league} {season}: team plays itself")
    if (frame[["home_goals", "away_goals"]] < 0).any().any():
        raise ValueError(f"{league} {season}: negative score")
    xg_complete = frame[["home_xg", "away_xg"]].notna().all(axis=1)
    if (frame.loc[xg_complete, ["home_xg", "away_xg"]] < 0).any().any():
        raise ValueError(f"{league} {season}: negative xG")
    audit = {
        "raw_rows": len(raw),
        "accepted_rows": len(frame),
        "excluded_rows": len(raw) - len(frame),
        "excluded_completed_nonleague": int(nonleague.sum()),
        "xg_complete_rows": int(xg_complete.sum()),
        "xg_missing_rows": int((~xg_complete).sum()),
    }
    return frame.sort_values(["date", "home", "away"]).reset_index(drop=True), audit


def project_history() -> pd.DataFrame:
    epl = pd.read_csv(ROOT / "data/matches.csv")
    epl["league"] = "epl"
    epl["season"] = epl["season"].str.replace("epl_", "", regex=False)
    other = pd.read_csv(ROOT / "data/league_matches.csv")
    columns = ["league", "season", "date", "home", "away", "home_goals", "away_goals"]
    return pd.concat([epl[columns], other[columns]], ignore_index=True).sort_values(
        ["league", "season", "date", "home", "away"]
    ).reset_index(drop=True)


def audit_against_project(enriched: pd.DataFrame, reference: pd.DataFrame) -> dict:
    keys = ["league", "season", "date", "home", "away"]
    scores = ["home_goals", "away_goals"]
    left = reference[keys + scores].copy()
    right = enriched[keys + scores].copy()
    left["date"] = pd.to_datetime(left["date"]).dt.strftime("%Y-%m-%d")
    right["date"] = pd.to_datetime(right["date"]).dt.strftime("%Y-%m-%d")
    merged = left.merge(right, on=keys, how="outer", suffixes=("_project", "_source"), indicator=True)
    unmatched = int((merged["_merge"] != "both").sum())
    score_mismatches = int(
        (
            (merged["_merge"] == "both")
            & (
                (merged["home_goals_project"] != merged["home_goals_source"])
                | (merged["away_goals_project"] != merged["away_goals_source"])
            )
        ).sum()
    )
    if unmatched or score_mismatches or len(left) != len(right):
        raise ValueError(
            f"Historical audit failed: project={len(left)}, source={len(right)}, "
            f"unmatched={unmatched}, score_mismatches={score_mismatches}"
        )
    return {
        "project_rows": len(left),
        "source_rows": len(right),
        "matched_rows": len(left),
        "unmatched_rows": unmatched,
        "score_mismatches": score_mismatches,
        "status": "exact_match",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-repository",
        type=Path,
        default=ROOT.parent / "reference/sports-stats-analysis",
    )
    args = parser.parse_args()
    tables = []
    source_files = []
    for league, expected in LEAGUES.items():
        for year in range(2019, 2025):
            season = f"{year}-{year + 1}"
            relative = Path("data/raw/fbref") / f"{league}_{season}" / "schedule_results.csv"
            content = read_git_file(args.source_repository, relative)
            normalized, audit = normalize_schedule(
                pd.read_csv(io.BytesIO(content)), league, season
            )
            if len(normalized) != expected:
                raise ValueError(f"{relative}: expected {expected}, got {len(normalized)}")
            tables.append(normalized)
            source_files.append(
                {
                    "league": league,
                    "season": season,
                    "source_path": relative.as_posix(),
                    "sha256": sha256(content),
                    **audit,
                }
            )

    enriched = pd.concat(tables, ignore_index=True).sort_values(
        ["league", "date", "home", "away"]
    ).reset_index(drop=True)
    exact_audit = audit_against_project(enriched, project_history())
    output = ROOT / "data/enriched_matches.csv"
    enriched.to_csv(output, index=False)
    missing = enriched[enriched[["home_xg", "away_xg"]].isna().any(axis=1)]
    manifest = {
        "protocol": "0.9",
        "source_repository": SOURCE_REPOSITORY,
        "source_commit": SOURCE_COMMIT,
        "import_date": IMPORT_DATE,
        "files": source_files,
        "fixture_audit": exact_audit,
        "normalized_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "normalized_rows": len(enriched),
        "league_rows": enriched.groupby("league").size().to_dict(),
        "xg_complete_rows": int(enriched[["home_xg", "away_xg"]].notna().all(axis=1).sum()),
        "xg_missing_rows": len(missing),
        "missing_xg_fixtures": missing[
            ["league", "season", "date", "home", "away", "home_goals", "away_goals"]
        ].replace({np.nan: None}).to_dict("records"),
        "checks": [
            "exact fixture, date and score match against current project data",
            "expected season counts for every league",
            "duplicate fixtures",
            "teams differ and scores are nonnegative",
            "xG missingness recorded without goal-based imputation",
        ],
        "license_note": "The repository is private; establish source-data terms before public redistribution.",
    }
    (ROOT / "data/enriched_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
