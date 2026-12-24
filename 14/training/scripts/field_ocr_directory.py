"""Local, effective-dated directory import and diagnostic matching."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import json
import re
import unicodedata

from app.ml.normalization import normalize_plate
from training.scripts.ocr_metrics import edits


@dataclass(frozen=True)
class Entry:
    id: str
    label: str
    aliases: tuple[str, ...]
    plate: str | None
    start: date | None
    end: date | None


def load_directory(path, kind):
    if kind not in {"vehicles", "drivers"}:
        raise ValueError("Unknown directory type")
    if path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
    elif path.suffix.casefold() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        raise ValueError("Directory requires CSV or a JSON array")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Directory must contain records")
    result = []
    id_key, label_key = ("vehicle_id", "vehicle_model") if kind == "vehicles" else ("driver_id", "full_name")
    for row in rows:
        id_, label = row.get(id_key), row.get(label_key)
        if not isinstance(id_, str) or not id_.strip() or not isinstance(label, str) or not label.strip():
            raise ValueError("Directory record lacks ID or name")
        aliases = row.get("aliases") or []
        if isinstance(aliases, str):
            aliases = aliases.split("|")
        if not isinstance(aliases, list) or any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
            raise ValueError("Invalid directory aliases")
        start, end = [date.fromisoformat(row[k]) if row.get(k) else None for k in ("valid_from", "valid_to")]
        if start is not None and end is not None and start > end:
            raise ValueError("Invalid directory period")
        plate = normalize_plate(str(row.get("vehicle_plate", "")), []).value if kind == "vehicles" else None
        if kind == "vehicles" and plate is None:
            raise ValueError("Invalid directory plate")
        result.append(Entry(id_.strip(), label.strip(), tuple(a.strip() for a in aliases), plate, start, end))
    history = defaultdict(list)
    for entry in result:
        history[entry.id].append(entry)
    for records in history.values():
        ordered = sorted(records, key=lambda entry: entry.start or date.min)
        if any((earlier.end or date.max) >= (later.start or date.min) for earlier, later in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping periods for the same directory ID")
    return tuple(result)


def active(entries, document_date):
    if document_date is None:
        return []
    day = date.fromisoformat(document_date)
    return [e for e in entries if (e.start is None or e.start <= day) and (e.end is None or day <= e.end)]


CONFUSIONS = {frozenset(pair) for pair in ("О0", "В8", "З3", "Б6", "Т7", "УЧ", "01", "17")}
PLATE_GLYPHS = str.maketrans("ABEKMHOPCTYX", "АВЕКМНОРСТУХ")


def compact_plate(text):
    return re.sub(r"[ .-]", "", text.upper()).translate(PLATE_GLYPHS)


def weighted_distance(a, b):
    """Edit cost in half-units. Only declared substitutions cost one half."""
    row = list(range(0, 2 * len(b) + 1, 2))
    for i, x in enumerate(a, 1):
        next_row = [2 * i]
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1 if frozenset((x, y)) in CONFUSIONS else 2
            next_row.append(min(row[j] + 2, next_row[-1] + 2, row[j - 1] + cost))
        row = next_row
    return row[-1] / 2


def plate_match(text, entries):
    exact = normalize_plate(text, []).value
    matches = {e.id for e in entries if exact is not None and e.plate == exact}
    if matches:
        return {"status": "exact" if len(matches) == 1 else "ambiguous", "ids": sorted(matches)}
    cleaned = compact_plate(text)
    if not 7 <= len(cleaned) <= 10 or not cleaned.isalnum():
        return {"status": "invalid_format", "ids": []}
    near = []
    for e in entries:
        distance = sum(edits(cleaned, e.plate).values())
        weighted = weighted_distance(cleaned, e.plate)
        if distance <= 2 and weighted <= 1:
            near.append((weighted, distance, e.id))
    best = min((row[:2] for row in near), default=None)
    ids = sorted({row[2] for row in near if row[:2] == best})
    alternatives = sorted({row[2] for row in near})
    status = "out_of_directory" if exact is not None else "invalid_format"
    if alternatives:
        status = "ambiguous_near" if len(alternatives) > 1 else "near"
    return {"status": status, "ids": ids, "nearby_ids": alternatives,
            "distance": best[1] if best else None, "weighted_distance": best[0] if best else None}


def words(text):
    return re.findall(r"[^\W_]+(?:-[^\W_]+)*", unicodedata.normalize("NFC", text).casefold().replace("ё", "е"))


def model_key(text):
    return " ".join(words(text)).translate(str.maketrans("авекмнорстух", "abekmhopctyx"))


def model_match(text, entries):
    expected = model_key(text)
    exact = [e for e in entries if expected and any(expected == model_key(v) for v in (e.label, *e.aliases))]
    if exact:
        return {"status": "model_alias" if len({model_key(e.label) for e in exact}) == 1 else "ambiguous",
                "ids": sorted({e.id for e in exact})}
    near = {e.id for e in entries for v in (e.label, *e.aliases)
            if len(expected) >= 5 and sum(edits(expected, model_key(v)).values()) == 1}
    return {"status": "ambiguous_near" if len(near) > 1 else "near" if near else "out_of_directory",
            "ids": sorted(near)}


def driver_match(text, entries):
    observed = words(text)
    buckets = {"full": set(), "initials": set(), "near": set()}
    for entry in entries:
        for variant in (entry.label, *entry.aliases):
            expected = words(variant)
            if len(observed) >= 2 and all(len(w) > 1 for w in observed) and sorted(observed) == sorted(expected):
                buckets["full"].add(entry.id)
            if len(expected) >= 2 and len(observed) == len(expected):
                initials = [expected[0], *(word[0] for word in expected[1:])]
                if sorted(observed) == sorted(initials):
                    buckets["initials"].add(entry.id)
                elif all(len(w) > 1 for w in observed) and sum(edits(" ".join(sorted(observed)),
                                                                  " ".join(sorted(expected))).values()) == 1:
                    buckets["near"].add(entry.id)
    for status, ids in buckets.items():
        if ids:
            return {"status": status if len(ids) == 1 else "ambiguous", "ids": sorted(ids)}
    return {"status": "out_of_directory", "ids": []}
