"""Read-only projection of saved resolver values onto document and fleet summaries."""
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from app.ml.field_schema import canonical_classes
from app.ml.normalization import normalize_plate
from app.ml.validation import trip_duration


CLASSES = canonical_classes()
DISTANCE_REPORTED = "reported_distance_km"
DISTANCE_CALCULATED = "calculated_distance_km"
WORK_REPORTED = "reported_working_minutes"
DURATION_CALCULATED = "calculated_duration_minutes"
QUANTITIES = (DISTANCE_REPORTED, DISTANCE_CALCULATED, WORK_REPORTED, DURATION_CALCULATED)
DUPLICATE_KEYS = ("doc_date", "vehicle_plate", "odometer_start", "odometer_end", "departure_time", "return_time")
Status = Literal["complete", "partial", "unresolved", "unavailable"]


class Value(BaseModel):
    value: str | None = None
    status: Literal["normalized", "computed", "missing", "ambiguous", "conflict", "confirmed", "confirmed_empty"]
    recognized: bool = False
    source: Literal["resolver", "operator", "calculation"] | None = None
    inputs: list[str] = []
    reason: str | None = None
    preliminary: bool = True


class Check(BaseModel):
    rule_code: str
    status: str
    severity: str
    explanation: str


class Completeness(BaseModel):
    known: int
    expected: int
    missing: int
    ambiguous: int
    confirmed: int


class Bill(BaseModel):
    id: UUID
    source_id: UUID
    run_id: UUID
    grouping_status: str
    review_status: str
    fields: dict[str, Value]
    quantities: dict[str, Value]
    checks: list[Check]
    completeness: Completeness
    exclusions: list[str]
    plate: str | None


class Metric(BaseModel):
    value: str | None
    included: int
    total: int
    excluded: int
    exclusion_reasons: dict[str, int]
    status: Status
    provenance: dict[str, int]
    preliminary: bool


class Period(BaseModel):
    start: date | None
    end: date | None


class Day(BaseModel):
    date: date
    waybills: int
    metrics: dict[str, Metric]


class Vehicle(BaseModel):
    plate: str
    models: list[str]
    waybills: int
    represented_dates: int
    period: Period
    metrics: dict[str, Metric]
    discrepancies: int
    missing_values: int
    ambiguous_waybills: int


class Overview(BaseModel):
    documents: int
    waybills: int
    period: Period
    completeness: Completeness
    status: Status
    metrics: dict[str, Metric]
    days: list[Day]
    discrepancies: int
    unresolved_groups: int
    unidentified_waybills: int
    undated_waybills: int
    potential_duplicates: int


def field_projection(name, snapshot):
    info = snapshot["field_review"][name]
    value = info["effective_value"]
    confirmation = info["confirmation_status"]
    state = snapshot["fields"][name]["state"]
    recognized = any(c["recognition"]["raw_text"] for c in snapshot.get("field_candidates", {}).get(name, ()))
    if confirmation in {"confirmed", "confirmed_empty"}:
        return Value(value=None if value is None else str(value), status=confirmation, recognized=recognized,
                     source="operator", preliminary=False)
    if value is not None:
        return Value(value=str(value), status="normalized", recognized=recognized, source="resolver")
    unavailable = {"conflicting_values": "conflict", "multiple_candidates": "ambiguous"}
    return Value(status=unavailable.get(state, "missing"), recognized=recognized, reason=state)


def computed(fields, names, number, reason):
    inputs = [fields[name] for name in names]
    if number is None:
        status = next((s for s in ("conflict", "ambiguous") if any(v.status == s for v in inputs)), "missing")
        if reason in {"possible_midnight_crossing", "equal_times_ambiguous"}:
            status = "ambiguous"
        return Value(status=status, reason=reason, inputs=list(names))
    return Value(value=str(number), status="computed", source="calculation", inputs=list(names),
                 preliminary=any(v.preliminary for v in inputs))


def completeness(bills):
    values = [value for bill in bills for value in bill.fields.values()]
    return Completeness(known=sum(v.value is not None for v in values), expected=len(values),
                        missing=sum(v.value is None and v.status not in {"ambiguous", "conflict"} for v in values),
                        ambiguous=sum(v.status in {"ambiguous", "conflict"} for v in values),
                        confirmed=sum(v.status == "confirmed" for v in values))


def project(row):
    snapshot = row["snapshot"]
    fields = {name: field_projection(name, snapshot) for name in CLASSES}
    effective = {name: item["effective_value"] for name, item in snapshot["field_review"].items()}
    start, end = effective.get("odometer_start"), effective.get("odometer_end")
    delta = end - start if start is not None and end is not None else None
    duration, time_reason = trip_duration(effective, row["context"])
    amounts = {
        DISTANCE_REPORTED: fields["distance_km"],
        DISTANCE_CALCULATED: computed(fields, ("odometer_start", "odometer_end"),
                                      delta if delta is not None and delta >= 0 else None,
                                      "negative_odometer_difference" if delta is not None else "odometer_unavailable"),
        WORK_REPORTED: fields["working_hours"],
        DURATION_CALCULATED: computed(fields, ("departure_time", "return_time"), duration, time_reason),
    }
    checks = [Check.model_validate(rule) for rule in snapshot["validation_results"]]
    plate = fields["vehicle_plate"].value
    if plate is not None and normalize_plate(plate, []).value != plate:
        plate = None
    exclusions = []
    if row["grouping_status"] != "complete":
        exclusions.append("unresolved_grouping")
    if plate is None:
        exclusions.append("unidentified_vehicle")
    if any(check.rule_code == "V010" and check.explanation == "potential_logical_duplicate" for check in checks):
        exclusions.append("potential_duplicate")
    bill = Bill(id=row["id"], source_id=row["source_id"], run_id=row["run_id"], grouping_status=row["grouping_status"],
                review_status=row["review_status"], fields=fields, quantities=amounts, checks=checks,
                exclusions=exclusions, plate=plate,
                completeness=Completeness(known=0, expected=0, missing=0, ambiguous=0, confirmed=0))
    bill.completeness = completeness([bill])
    return bill


def flag_duplicates(bills):
    groups = defaultdict(list)
    for bill in bills:
        key = tuple(bill.fields[name].value for name in DUPLICATE_KEYS)
        if bill.plate and all(value is not None for value in key):
            groups[key].append(bill)
    for group in groups.values():
        if len(group) > 1:
            for bill in group:
                if "potential_duplicate" not in bill.exclusions:
                    bill.exclusions.append("potential_duplicate")


def metric(bills, name, average=False):
    reasons, provenance = Counter(), Counter()
    accepted = []
    for bill in bills:
        value = bill.quantities[name]
        if bill.exclusions:
            reasons.update(bill.exclusions)
        elif value.value is None:
            reasons[value.reason or value.status] += 1
        else:
            accepted.append(value)
            provenance[value.source] += 1
    count = len(accepted)
    total = None
    if count:
        with localcontext() as arithmetic:
            arithmetic.prec = 64
            total = sum(Decimal(item.value) for item in accepted)
            if average:
                total = (total / count).quantize(Decimal("0.000001"))
    return Metric(value=None if total is None else format(total, "f"), included=count, total=len(bills),
                  excluded=len(bills) - count, exclusion_reasons=dict(reasons), provenance=dict(provenance),
                  status="complete" if count and count == len(bills) else "partial" if count else
                  "unresolved" if bills else "unavailable", preliminary=count != len(bills) or not count or
                  any(item.preliminary for item in accepted))


def totals(bills, averages=False):
    values = {name: metric(bills, name) for name in QUANTITIES}
    if averages:
        values["average_distance_km"] = metric(bills, DISTANCE_REPORTED, average=True)
        values["average_working_minutes"] = metric(bills, WORK_REPORTED, average=True)
    return values


def date_buckets(bills):
    groups = defaultdict(list)
    for bill in bills:
        value = bill.fields["doc_date"].value
        if value is not None:
            groups[date.fromisoformat(value)].append(bill)
    return groups


def period(dates):
    return Period(start=min(dates, default=None), end=max(dates, default=None))


def discrepancies(bills):
    return sum(check.rule_code in {"V001", "V002", "V004", "V009"} and check.status in {"warning", "failed"}
               for bill in bills for check in bill.checks)


def overview(bills, documents):
    days = date_buckets(bills)
    coverage = completeness(bills)
    counts = totals(bills)
    complete = coverage.known == coverage.expected and all(amount.status == "complete" for amount in counts.values())
    status = "unavailable" if not bills else "unresolved" if not coverage.known else "complete" if complete else "partial"
    return Overview(documents=documents, waybills=len(bills), period=period(days), status=status, completeness=coverage,
                    metrics=counts, days=[Day(date=day, waybills=len(rows), metrics=totals(rows))
                                          for day, rows in sorted(days.items())], discrepancies=discrepancies(bills),
                    unresolved_groups=sum(b.grouping_status != "complete" for b in bills),
                    unidentified_waybills=sum(b.plate is None for b in bills),
                    undated_waybills=len(bills) - sum(map(len, days.values())),
                    potential_duplicates=sum("potential_duplicate" in b.exclusions for b in bills))


def vehicles(bills):
    groups = defaultdict(list)
    for bill in bills:
        if bill.plate is not None:
            groups[bill.plate].append(bill)
    output = []
    for plate, rows in sorted(groups.items()):
        dates = date_buckets(rows)
        output.append(Vehicle(plate=plate, models=model_names(rows), waybills=len(rows), represented_dates=len(dates),
                              period=period(dates), metrics=totals(rows, averages=True),
                              discrepancies=discrepancies(rows), missing_values=completeness(rows).missing,
                              ambiguous_waybills=sum(bool(b.exclusions or b.completeness.ambiguous) for b in rows)))
    return output


def model_names(bills):
    return sorted({b.fields["vehicle_model"].value for b in bills if b.fields["vehicle_model"].value is not None})
