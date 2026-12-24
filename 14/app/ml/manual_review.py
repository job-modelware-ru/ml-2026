from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
import re

from app.ml.field_candidates import provisional_value, unavailable_reason


ACTIONS = {"select_candidate", "correct_value", "add_value", "confirm_unchanged", "confirm_empty"}


@dataclass(frozen=True)
class FieldCorrection:
    correction_id: str
    waybill_id: str
    class_id: int
    class_name: str
    previous_value: str | int | None
    corrected_value: str | int | None
    selected_candidate_id: str | None
    correction_reason: str
    operator_id: str
    created_at: str
    action: str


def operator_event(operator_id, created_at):
    if not isinstance(operator_id, str) or not operator_id.strip():
        raise ValueError("An explicit operator ID is required")
    if not isinstance(created_at, str):
        raise ValueError("An explicit event timestamp is required")
    timestamp = datetime.fromisoformat(created_at)
    if timestamp.utcoffset() is None:
        raise ValueError("Event timestamp must include its UTC offset")
    return timestamp


def operator_value(normalizer, field, value):
    name = field.class_name
    if name in {"distance_km", "working_hours"}:
        if type(value) not in {str, int} or not re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,16})?", str(value)):
            raise ValueError("Expected an exact nonnegative number in km or minutes")
        number = Decimal(value)
        if name == "working_hours" and number == number.to_integral_value():
            return int(number)
        return format(number, "f")
    if name in {"odometer_start", "odometer_end"}:
        if type(value) is not int or not 0 <= value < 10**18:
            raise ValueError("Expected an integer odometer value")
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty field value")
    parsed = normalizer.parse_text(name, value, [])
    if parsed.status != "normalized":
        raise ValueError("Operator value cannot be normalized")
    return parsed.value


def apply_corrections(waybill_id, fields, candidates, normalizer, context):
    current = {name: {"confirmation_status": "unconfirmed",
                      "effective_value": provisional_value(field, candidates[name]), "correction_id": None}
               for name, field in fields.items()}
    corrected, ids = [], set()
    previous_time = None
    for row in context.get("corrections", ()):
        event = FieldCorrection(**row)
        field = fields[event.class_name]
        if (event.waybill_id != waybill_id or type(event.class_id) is not int or field.class_id != event.class_id
                or not isinstance(event.correction_id, str) or not event.correction_id.strip()
                or event.correction_id in ids or event.action not in ACTIONS
                or not isinstance(event.correction_reason, str) or not event.correction_reason.strip()):
            raise ValueError("Invalid field correction")
        timestamp = operator_event(event.operator_id, event.created_at)
        if previous_time is not None and timestamp < previous_time:
            raise ValueError("Correction history must be chronological")
        previous_time = timestamp
        previous = current[event.class_name]["effective_value"]
        if event.previous_value != previous or type(event.previous_value) is not type(previous):
            raise ValueError("Correction does not match the previous effective value")
        ids.add(event.correction_id)
        if event.action == "confirm_empty":
            if event.corrected_value is not None or event.selected_candidate_id is not None:
                raise ValueError("Empty confirmation must have no value or candidate")
            value = None
        else:
            value = operator_value(normalizer, field, event.corrected_value)
            if event.action == "select_candidate":
                chosen = next((c["normalization"] for c in candidates[event.class_name]
                               if c["candidate_id"] == event.selected_candidate_id), None)
                if chosen is None or chosen["normalization_status"] != "normalized" or chosen["normalized_value"] != value:
                    raise ValueError("Selected candidate does not provide the confirmed value")
            elif event.selected_candidate_id is not None:
                raise ValueError("Use select_candidate to reference a detection")
            if event.action == "confirm_unchanged" and previous != value:
                raise ValueError("Unchanged confirmation must use the current value")
            if event.action == "add_value" and previous is not None:
                raise ValueError("Manual addition requires an absent effective value")
            if event.action == "correct_value" and (previous is None or previous == value):
                raise ValueError("Correction requires a different existing value")
        status = "confirmed_empty" if value is None else "confirmed"
        current[event.class_name] = {"confirmation_status": status, "effective_value": value,
                                     "correction_id": event.correction_id, "confirmed_value": value}
        corrected.append(asdict(event))
    return current, corrected


def readiness(fields, candidates, current, required, rules, context):
    missing, invalid, unconfirmed, conflicts = [], [], [], []
    for name in required:
        field, value = fields[name], current[name]
        if value["confirmation_status"] == "confirmed":
            continue
        reason = unavailable_reason(field, candidates[name])
        if value["confirmation_status"] == "confirmed_empty" or reason in {"missing_detection", "missing_recognition"}:
            missing.append(name)
        if value["confirmation_status"] == "unconfirmed":
            unconfirmed.append(name)
            if field.state == "conflicting_values":
                conflicts.append(name)
            if reason in {"unparseable_value", "ambiguous_value"}:
                invalid.append(name)
    blocking = [{"rule_code": r["rule_code"], "reason": r["explanation"]} for r in rules
                if (r["status"] == "failed" and r["severity"] == "error")
                or (r["rule_code"] == "V003" and r["status"] == "warning")]
    warning_codes = {r["rule_code"] for r in rules if r["status"] == "warning"}
    acknowledged = []
    for event in context.get("warning_acknowledgements", ()):
        if set(event) != {"rule_code", "operator_id", "created_at"} or event["rule_code"] not in warning_codes:
            raise ValueError("Warning acknowledgement must reference a current warning")
        operator_event(event["operator_id"], event["created_at"])
        acknowledged.append(event)
    warnings = [{"rule_code": code, "acknowledged": any(a["rule_code"] == code for a in acknowledged)}
                for code in sorted(warning_codes)]
    return {"can_confirm": not any((missing, invalid, unconfirmed, conflicts, blocking)), "can_save_draft": True,
            "missing_required_fields": missing, "invalid_fields": invalid, "unconfirmed_fields": unconfirmed,
            "unresolved_conflicts": conflicts, "blocking_issues": blocking, "warnings": warnings,
            "warning_acknowledgements": acknowledged}
