from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, localcontext
import json
from pathlib import Path
import re
from statistics import median

import yaml

from app.ml.field_candidates import unavailable_reason
from app.ml.field_schema import canonical_classes
from app.ml.normalization import PLATE_PATTERN


DEFAULT = Path(__file__).with_name("validation.v1.yaml")
DESCRIPTION = {
    "V001": "End odometer is below start", "V002": "Reported distance differs from odometer delta",
    "V003": "Departure and return order is ambiguous", "V004": "Working time differs from configured duration",
    "V005": "Passenger registration plate format", "V006": "Calendar date and configured bounds",
    "V007": "Expected field has no usable value", "V008": "Recognition or detection needs review",
    "V009": "Odometer continuity across verified consecutive records", "V010": "Possible duplicate",
    "V011": "Page grouping ambiguity", "V012": "Configured distance and speed checks",
}


def exact_decimal(value):
    if type(value) not in (int, str, Decimal):
        raise ValueError("Decimal settings require an integer or decimal string")
    try:
        result = Decimal(value)
    except ArithmeticError as exc:
        raise ValueError("Invalid decimal") from exc
    if not result.is_finite() or result < 0:
        raise ValueError("Expected finite nonnegative decimal")
    return result


def load_config(path=DEFAULT):
    configuration = yaml.safe_load(path.read_text(encoding="utf-8"))
    if set(configuration) != {"version", "rules"} or not configuration["version"]:
        raise ValueError("Invalid validation configuration")
    rules = configuration["rules"]
    if rules.keys() != DESCRIPTION.keys():
        raise ValueError("Expected rules V001 to V012")
    classes = set(canonical_classes())
    baseline = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))["rules"] if path != DEFAULT else rules
    for code, rule in rules.items():
        if (type(rule["enabled"]) is not bool or not isinstance(rule["rule_version"], str)
                or rule["severity"] not in {"info", "warning", "error"}
                or not isinstance(rule["required_fields"], list) or not set(rule["required_fields"]) <= classes
                or not set(baseline[code]["required_fields"]) <= set(rule["required_fields"])):
            raise ValueError("Invalid rule definition")
        if "tolerance" in rule:
            exact_decimal(rule["tolerance"])
        if code == "V007" and rule["required_fields"] != canonical_classes():
            raise ValueError("All canonical fields must be required")
        if code == "V003" and rule.get("mode") != "manual":
            raise ValueError("Midnight rollover requires operator confirmation")
        if code == "V004" and rule.get("duration_basis") not in {None, "elapsed", "elapsed_minus_breaks"}:
            raise ValueError("Invalid duration basis")
        if code == "V006":
            thresholds = rule["thresholds"]
            bounds = [date.fromisoformat(thresholds[k]) if thresholds[k] is not None else None
                      for k in ("min_date", "max_date")]
            days = thresholds["max_future_days"]
            if (all(bounds) and bounds[0] > bounds[1]) or (days is not None and (type(days) is not int or days < 0)):
                raise ValueError("Invalid date bounds")
        if code in {"V008", "V012"}:
            for value in rule["thresholds"].values():
                if value is not None:
                    quantity = exact_decimal(value)
                    if code == "V008" and quantity > 1:
                        raise ValueError("Invalid confidence threshold")
    # Check that all effective settings can be serialized without loss.
    json.dumps(configuration, allow_nan=False)
    return configuration


@dataclass(frozen=True)
class RuleResult:
    rule_code: str
    rule_version: str
    description: str
    required_fields: list[str]
    configuration: dict
    status: str
    severity: str
    evidence: dict
    explanation: str
    requires_manual_review: bool = True


def outcome(status, reason, **evidence):
    return status, reason, evidence


def minutes(value):
    hour, minute = map(int, value.split(":"))
    return hour*60 + minute


def trip_duration(values, context):
    departure, returned = (values.get(k) for k in ("departure_time", "return_time"))
    if departure is None or returned is None:
        return None, "time_missing_or_unresolved"
    delta = minutes(returned) - minutes(departure)
    offset = context.get("confirmed_return_day_offset")
    if offset is not None and (type(offset) is not int or offset < 0):
        return None, "return_day_context_invalid"
    if offset is None:
        return (None, "possible_midnight_crossing" if delta < 0 else "equal_times_ambiguous") if delta <= 0 else (delta, None)
    duration = delta + offset*1440
    return (duration, None) if duration >= 0 else (None, "return_day_context_conflicts")


class ValidationEngine:
    def __init__(self, config, reference_date=None):
        self.config = config
        self.reference_date = reference_date

    def validate(self, group, pages, fields, candidates, context, review):
        values = {name: item["effective_value"] for name, item in review.items()}
        state = (group, pages, fields, candidates, {**context, "field_review": review}, values)
        results = []
        independence = {"V005", "V006", "V007", "V008", "V009", "V010", "V011"}
        for code, description in DESCRIPTION.items():
            rule = self.config["rules"][code]
            unresolved = {name: unavailable_reason(fields[name], candidates[name])
                          if review[name]["confirmation_status"] == "unconfirmed" else "confirmed_empty"
                          for name in rule["required_fields"] if values[name] is None}
            if not rule["enabled"]:
                status, explanation, evidence = outcome("not_evaluated", "rule_disabled")
            elif (code == "V002" and values["odometer_start"] is not None and values["odometer_end"] is not None
                  and values["odometer_end"] < values["odometer_start"]):
                status, explanation, evidence = outcome("not_evaluated", "negative_odometer_difference",
                                                        calculated_distance=values["odometer_end"]-values["odometer_start"])
            elif unresolved and code not in independence:
                status, explanation, evidence = outcome("not_evaluated", "required_values_unavailable")
            else:
                with localcontext() as arithmetic:
                    arithmetic.prec = 64
                    status, explanation, evidence = getattr(self, code.lower())(state, rule)
            evidence["candidate_ids"] = {name: fields[name].candidate_ids for name in rule["required_fields"]}
            evidence["value_sources"] = {name: {"kind": "operator" if review[name]["correction_id"] else "ml_provisional",
                                               "correction_id": review[name]["correction_id"]}
                                         for name in rule["required_fields"] if values[name] is not None}
            if status == "not_evaluated" and rule["enabled"] and unresolved:
                evidence["unavailable_inputs"] = unresolved
            severity = "info" if status in {"passed", "not_evaluated"} else rule["severity"]
            if status == "warning" and severity == "error":
                severity = "warning"
            results.append(asdict(RuleResult(code, rule["rule_version"], description, rule["required_fields"],
                                             rule, status, severity, evidence, explanation)))
        return results

    @staticmethod
    def v001(state, rule):
        values = state[-1]
        start, end = values["odometer_start"], values["odometer_end"]
        return outcome("failed" if end < start else "passed", "odometer_order",
                       odometer_start=start, odometer_end=end, difference=end-start)

    @staticmethod
    def v002(state, rule):
        values = state[-1]
        calculated = values["odometer_end"] - values["odometer_start"]
        if calculated < 0:
            return outcome("not_evaluated", "negative_odometer_difference", calculated_distance=calculated)
        distance = exact_decimal(values["distance_km"])
        difference = distance - calculated
        return outcome("failed" if abs(difference) > exact_decimal(rule["tolerance"]) else "passed",
                       "distance_comparison", calculated_distance=calculated, reported_distance=str(distance),
                       difference=str(difference))

    @staticmethod
    def v003(state, rule):
        values, context = state[-1], state[-2]
        duration, reason = trip_duration(values, context)
        return outcome("warning" if reason else "passed", reason or "time_order",
                       departure_time=values["departure_time"], return_time=values["return_time"],
                       confirmed_return_day_offset=context.get("confirmed_return_day_offset"), elapsed_minutes=duration)

    @staticmethod
    def v004(state, rule):
        basis = rule["duration_basis"]
        if basis is None:
            return outcome("not_evaluated", "duration_basis_not_configured")
        values, context = state[-1], state[-2]
        elapsed, reason = trip_duration(values, context)
        if reason:
            return outcome("not_evaluated", reason)
        breaks = 0 if basis == "elapsed" else context.get("confirmed_break_minutes")
        if type(breaks) is not int or not 0 <= breaks <= elapsed:
            return outcome("not_evaluated", "break_minutes_unknown_or_invalid")
        calculated = elapsed - breaks
        reported = exact_decimal(values["working_hours"])
        delta = reported - calculated
        return outcome("warning" if abs(delta) > exact_decimal(rule["tolerance"]) else "passed",
                       "working_time_comparison", elapsed_minutes=elapsed, break_minutes=breaks,
                       calculated_minutes=calculated, reported_minutes=str(reported), difference=str(delta))

    @staticmethod
    def _format(state, name):
        candidates = state[3][name]
        value = state[-1][name]
        if value is not None:
            return "normalized", value
        if state[-2]["field_review"][name]["confirmation_status"] == "confirmed_empty":
            return "confirmed_empty", None
        if len(candidates) != 1 or candidates[0]["detection"]["confidence_group"] != "primary":
            return "unresolved", None
        n = candidates[0]["normalization"]
        return (n["warnings"][0] if n["warnings"] else "unresolved"), None

    def v005(self, state, rule):
        reason, value = self._format(state, "vehicle_plate")
        if value is not None:
            return outcome("passed", "supported_passenger_format", value=value)
        if reason == "plate_invalid_passenger_format":
            return outcome("failed", reason)
        if reason in {"plate_unsupported_format", "plate_ambiguous_glyph"}:
            return outcome("warning", reason)
        return outcome("not_evaluated", reason)

    def v006(self, state, rule):
        reason, value = self._format(state, "doc_date")
        if value is None:
            if reason == "date_impossible":
                return outcome("failed", reason)
            if reason in {"date_missing_or_short_year", "date_format_unrecognized"}:
                return outcome("warning", reason)
            return outcome("not_evaluated", reason)
        parsed = date.fromisoformat(value)
        limits = rule["thresholds"]
        for k, outside in (("min_date", lambda bound: parsed < bound), ("max_date", lambda bound: parsed > bound)):
            if limits[k] is not None and outside(date.fromisoformat(limits[k])):
                return outcome("failed", "date_outside_configured_bounds", date=value, bound=k)
        days = limits["max_future_days"]
        if days is not None and self.reference_date is None:
            return outcome("not_evaluated", "reference_date_required", date=value, calendar_valid=True)
        if days is not None and (parsed-self.reference_date).days > days:
            return outcome("failed", "date_after_reference_limit", date=value, reference_date=self.reference_date.isoformat())
        return outcome("passed", "calendar_date", date=value)

    @staticmethod
    def v007(state, rule):
        _, _, fields, candidates, context, values = state
        checks = []
        for name in rule["required_fields"]:
            confirmation = context["field_review"][name]["confirmation_status"]
            state = (confirmation if confirmation != "unconfirmed" or values[name] is not None
                     else unavailable_reason(fields[name], candidates[name]))
            checks.append({"field": name, "state": state, "confirmation_status": confirmation,
                           "candidate_ids": fields[name].candidate_ids})
        return outcome("passed" if all(c["state"] == "confirmed" for c in checks) else "warning",
                       "required_field_confirmation", fields=checks, can_save_draft=True)

    @staticmethod
    def v008(state, rule):
        notes = {}
        missing_scores = {}
        observed = 0
        historical = {}
        conflict_fields = []
        historical_conflicts = []
        for name, candidates in state[3].items():
            confirmed = state[-2]["field_review"][name]["confirmation_status"] != "unconfirmed"
            observations = historical if confirmed else notes
            if state[2][name].state == "conflicting_values":
                (historical_conflicts if confirmed else conflict_fields).append(name)
            for candidate in candidates:
                d, r, n = (candidate[k] for k in ("detection", "recognition", "normalization"))
                observed += 1
                flags = []
                if d["confidence_group"] == "candidate":
                    flags.append("candidate_confidence_group")
                if r["recognition_status"] != "recognized":
                    flags.append(r["recognition_status"])
                if r["occupancy_status"] != "likely_filled":
                    flags.append(r["occupancy_status"])
                if n["normalization_status"] != "normalized":
                    flags.append(n["normalization_status"])
                for label, score in (("detection", d["confidence"]), ("recognition", r["recognition_confidence"])):
                    threshold = rule["thresholds"].get(f"min_{label}_confidence")
                    if threshold is not None:
                        if score is None and not confirmed:
                            missing_scores.setdefault(candidate["candidate_id"], []).append(label)
                        elif score is not None and Decimal(str(score)) < exact_decimal(threshold):
                            flags.append(f"low_{label}_confidence")
                if flags:
                    observations[candidate["candidate_id"]] = list(dict.fromkeys(flags))
        if not observed:
            return outcome("not_evaluated", "no_candidates")
        status = "warning" if notes or conflict_fields else "not_evaluated" if missing_scores else "passed"
        return outcome(status, "candidate_reliability", observations=notes, unavailable_scores=missing_scores,
                       candidate_count=observed, historical_observations=historical,
                       conflicts=conflict_fields, historical_conflicts=historical_conflicts)

    @staticmethod
    def v009(state, rule):
        _, _, _, _, context, values = state
        vehicle = context.get("confirmed_vehicle_id")
        key = context.get("contiguous_previous_waybill_id")
        prior = [p for p in context.get("previous_documents", ())
                 if key and p.get("waybill_id") == key and p.get("confirmed_vehicle_id") == vehicle]
        if (not vehicle or len(prior) != 1 or key == state[0]["waybill_id"] or context.get("odometer_replaced") is not False
                or context.get("intermediate_trips_excluded") is not True):
            return outcome("not_evaluated", "consecutive_history_not_verified")
        previous = prior[0]
        review_plate = context["field_review"]["vehicle_plate"]
        plate = (review_plate["effective_value"] if review_plate["confirmation_status"] == "confirmed"
                 else context.get("confirmed_vehicle_plate"))
        if (not isinstance(plate, str) or not PLATE_PATTERN.fullmatch(plate)
                or previous.get("confirmed_vehicle_plate") != plate):
            return outcome("not_evaluated", "vehicle_plate_not_verified")
        if values["doc_date"] is None or values["odometer_start"] is None:
            return outcome("not_evaluated", "required_values_unavailable")
        try:
            ordered = date.fromisoformat(previous["doc_date"]) <= date.fromisoformat(values["doc_date"])
        except (KeyError, ValueError, TypeError):
            ordered = False
        if (not ordered or type(previous.get("confirmed_odometer_end")) is not int
                or previous["confirmed_odometer_end"] < 0):
            return outcome("not_evaluated", "previous_reading_or_order_unavailable")
        start, end = values["odometer_start"], previous["confirmed_odometer_end"]
        return outcome("warning" if abs(start-end) > exact_decimal(rule["tolerance"]) else "passed",
                       "odometer_continuity", previous_waybill_id=key, previous_odometer_end=end,
                       current_odometer_start=start, difference=start-end)

    @staticmethod
    def v010(state, rule):
        group, _, _, _, context, values = state
        previous = [p for p in context.get("previous_documents", ()) if
                    (p.get("record_id") != context.get("record_id") if p.get("record_id") and context.get("record_id")
                     else p.get("waybill_id") and p["waybill_id"] != group["waybill_id"])]
        source_id = group["source_document_id"]
        ingest = context.get("source_ingest_id")
        exact = [p["source_ingest_id"] for p in context.get("previous_documents", ())
                 if ingest and p.get("source_ingest_id") and p["source_ingest_id"] != ingest
                 and p.get("source_document_id") == source_id and re.fullmatch(r"pdf-[0-9a-f]{64}", source_id)]
        if exact:
            return outcome("warning", "exact_pdf_sha256_duplicate", prior_source_ingest_ids=sorted(set(exact)))
        if not previous and context.get("duplicate_search_complete") is not True:
            return outcome("not_evaluated", "duplicate_context_incomplete")
        vehicle = context.get("confirmed_vehicle_id")
        keys = rule["required_fields"]
        if not vehicle or any(context["field_review"][k]["confirmation_status"] != "confirmed" for k in keys):
            return outcome("not_evaluated", "logical_duplicate_keys_unavailable")
        similar = [p["waybill_id"] for p in previous if p.get("waybill_id") != group["waybill_id"]
                   and p.get("waybill_id") and p.get("confirmed_vehicle_id") == vehicle
                   and all(p.get("confirmed_values", {}).get(k) == values[k] for k in keys)]
        if similar:
            return outcome("warning", "potential_logical_duplicate", prior_waybill_ids=similar)
        if context.get("duplicate_search_complete") is not True:
            return outcome("not_evaluated", "duplicate_context_incomplete")
        return outcome("passed", "no_duplicate_in_supplied_context")

    @staticmethod
    def v011(state, rule):
        group = state[0]
        return outcome("passed" if group["grouping_status"] == "complete" and not group["warnings"] else "warning",
                       "grouping_proposal", grouping_status=group["grouping_status"], warnings=group["warnings"],
                       independently_confirmed=False)

    @staticmethod
    def v012(state, rule):
        values, context = state[-1], state[-2]
        distance = exact_decimal(values["distance_km"])
        thresholds = rule["thresholds"]
        checks, unavailable = {}, []
        if thresholds["max_distance_km"] is not None:
            checks["max_distance_km"] = distance > exact_decimal(thresholds["max_distance_km"])
        if thresholds["max_average_speed_kmh"] is not None:
            duration = context.get("confirmed_elapsed_minutes")
            if type(duration) is int and duration > 0:
                checks["max_average_speed_kmh"] = distance*60 > exact_decimal(thresholds["max_average_speed_kmh"])*duration
            else:
                unavailable.append("confirmed_elapsed_minutes")
        if thresholds["historical_median_multiplier"] is not None:
            history = context.get("confirmed_vehicle_distances_km")
            if history and context.get("confirmed_vehicle_id"):
                baseline = median(exact_decimal(v) for v in history)
                checks["historical_median_multiplier"] = distance > baseline*exact_decimal(thresholds["historical_median_multiplier"])
            else:
                unavailable.append("verified_vehicle_distance_history")
        status = "warning" if any(checks.values()) else "passed" if checks and not unavailable else "not_evaluated"
        return outcome(status, "distance_thresholds" if checks or unavailable else "thresholds_not_configured",
                       distance_km=str(distance), exceeded=checks, unavailable=unavailable)
