"""Validate the literature matrix and its coverage in the narrative review."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "data/literature_matrix.csv"
REVIEW_PATH = ROOT / "docs/literature_review.md"
AUDIT_PATH = ROOT / "results/literature_audit.json"
AS_OF = "2026-10-18"
AS_OF_YEAR = 2026

REQUIRED_COLUMNS = (
    "cite_key",
    "year",
    "authors",
    "title",
    "venue",
    "doi",
    "url",
    "direction",
    "data_scope",
    "method",
    "evaluation",
    "main_finding",
    "project_link",
    "limitation",
    "source_verified",
)
TEXT_COLUMNS = tuple(column for column in REQUIRED_COLUMNS if column != "doi")
DIRECTIONS = {
    "score_models",
    "ratings_ml",
    "xg_data",
    "probability_evaluation",
    "temporal_validity",
}
CITE_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]+$")
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
CITATION_PATTERN = re.compile(r"\[@([a-z][a-z0-9_]+)\]")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_matrix(path: Path = MATRIX_PATH) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = tuple(reader.fieldnames or ())
        missing = sorted(set(REQUIRED_COLUMNS) - set(fieldnames))
        extra = sorted(set(fieldnames) - set(REQUIRED_COLUMNS))
        if missing or extra:
            raise ValueError(f"Invalid literature columns; missing={missing}, extra={extra}")
        return [
            {column: (value or "").strip() for column, value in row.items()}
            for row in reader
        ]


def _duplicates(values: list[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def _validate_rows(rows: list[dict[str, str]]) -> list[str]:
    errors: list[str] = []
    if not rows:
        return ["Literature matrix is empty"]

    for index, row in enumerate(rows, start=2):
        key = row["cite_key"] or f"row_{index}"
        for column in TEXT_COLUMNS:
            if not row[column]:
                errors.append(f"{key}: empty {column}")
        if row["cite_key"] and not CITE_KEY_PATTERN.fullmatch(row["cite_key"]):
            errors.append(f"{key}: invalid cite_key")
        try:
            year = int(row["year"])
            if not 1900 <= year <= AS_OF_YEAR:
                errors.append(f"{key}: year outside 1900-{AS_OF_YEAR}")
        except ValueError:
            errors.append(f"{key}: year is not an integer")
        parsed = urlparse(row["url"])
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            errors.append(f"{key}: invalid source URL")
        if row["doi"] and not DOI_PATTERN.fullmatch(row["doi"]):
            errors.append(f"{key}: invalid DOI")
        if row["direction"] not in DIRECTIONS:
            errors.append(f"{key}: unknown direction {row['direction']!r}")
        if row["source_verified"].lower() != "true":
            errors.append(f"{key}: source is not marked verified")

    for label, values in {
        "cite_key": [row["cite_key"] for row in rows],
        "URL": [row["url"] for row in rows],
        "DOI": [row["doi"].lower() for row in rows if row["doi"]],
    }.items():
        duplicates = _duplicates(values)
        if duplicates:
            errors.append(f"Duplicate {label}: {duplicates}")
    return errors


def build_audit(
    rows: list[dict[str, str]], review_text: str, errors: list[str]
) -> dict[str, object]:
    keys = {row["cite_key"] for row in rows}
    cited_keys = set(CITATION_PATTERN.findall(review_text))
    missing_in_review = sorted(keys - cited_keys)
    unknown_in_review = sorted(cited_keys - keys)
    if missing_in_review:
        errors.append(f"Sources missing from review: {missing_in_review}")
    if unknown_in_review:
        errors.append(f"Unknown citations in review: {unknown_in_review}")

    direction_counts = dict(sorted(Counter(row["direction"] for row in rows).items()))
    years = [int(row["year"]) for row in rows]
    missing_doi = sorted(row["cite_key"] for row in rows if not row["doi"])
    return {
        "as_of": AS_OF,
        "status": "passed" if not errors else "failed",
        "sources_total": len(rows),
        "directions_total": len(direction_counts),
        "sources_by_direction": direction_counts,
        "publication_years": {"first": min(years), "last": max(years)},
        "citations_in_review": len(cited_keys & keys),
        "missing_doi_count": len(missing_doi),
        "missing_doi": missing_doi,
        "checks": {
            "required_columns": True,
            "unique_cite_keys": not _duplicates([row["cite_key"] for row in rows]),
            "unique_urls": not _duplicates([row["url"] for row in rows]),
            "all_sources_verified": all(
                row["source_verified"].lower() == "true" for row in rows
            ),
            "every_source_cited": not missing_in_review,
            "no_unknown_citations": not unknown_in_review,
        },
        "files": {
            "matrix": {
                "path": MATRIX_PATH.relative_to(ROOT).as_posix(),
                "sha256": sha256(MATRIX_PATH),
            },
            "review": {
                "path": REVIEW_PATH.relative_to(ROOT).as_posix(),
                "sha256": sha256(REVIEW_PATH),
            },
        },
        "errors": errors,
    }


def validate_literature(write_audit: bool = True) -> dict[str, object]:
    rows = read_matrix()
    review_text = REVIEW_PATH.read_text(encoding="utf-8")
    errors = _validate_rows(rows)
    audit = build_audit(rows, review_text, errors)
    if write_audit:
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = AUDIT_PATH.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(AUDIT_PATH)
    if errors:
        raise ValueError("Literature audit failed:\n- " + "\n- ".join(errors))
    return audit


def main() -> None:
    audit = validate_literature()
    print(
        "Literature audit passed: "
        f"{audit['sources_total']} sources, {audit['directions_total']} directions, "
        f"{audit['citations_in_review']} cited."
    )


if __name__ == "__main__":
    main()
