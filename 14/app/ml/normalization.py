from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re
import unicodedata
from typing import Protocol

from app.ml.field_schema import canonical_classes
from app.ml.field_occupancy import has_letters_or_digits


VERSION = "normalization-v1"
MONTHS = dict(zip(
    "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split(), range(1, 13)))
MONTHS.update(zip(
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(), range(1, 13)))
PLATE_LETTERS = "АВЕКМНОРСТУХ"
PLATE_MAP = str.maketrans("ABEKMHOPCTYX", PLATE_LETTERS)
PLATE_PATTERN = re.compile(rf"[{PLATE_LETTERS}][0-9]{{3}}[{PLATE_LETTERS}]{{2}}[0-9]{{2,3}}")
VALUE_TYPES = ("date", "text", "plate", "integer_km", "integer_km", "decimal_km", "time", "time",
               "duration_minutes", "text")


class FleetLookup(Protocol):
    def lookup(self, normalized_vehicle_model: str) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class Normalization:
    normalization_id: str
    recognition_id: str
    detection_id: str
    class_id: int
    class_name: str
    raw_text: str | None
    normalized_value: str | int | None
    suggested_value: str | int | None
    value_type: str
    normalization_status: str
    transformations: tuple[str, ...]
    warnings: tuple[str, ...]
    requires_manual_review: bool = True


@dataclass(frozen=True)
class Parsed:
    value: str | int | None = None
    status: str = "normalized"
    warning: str | None = None
    suggested: str | None = None


def invalid(code, status="unparseable"):
    return Parsed(status=status, warning=code)


def normalize_date(text, transformations):
    value = re.sub(r"\s+(?:г\.?|года)$", "", text.casefold())
    iso = re.fullmatch(r"([0-9]{4})-([0-9]{2})-([0-9]{2})", value)
    dmy = re.fullmatch(r"([0-9]{1,2})([./-])([0-9]{1,2})\2([0-9]{4})", value)
    russian = re.fullmatch(r"([0-9]{1,2}) ([а-яё]+) ([0-9]{4})", value)
    if iso:
        year, month, day = map(int, iso.groups())
    elif dmy:
        day, _, month, year = dmy.groups()
        year, month, day = int(year), int(month), int(day)
    elif russian and russian[2] in MONTHS:
        year, month, day = int(russian[3]), MONTHS[russian[2]], int(russian[1])
    elif re.fullmatch(r"[0-9]{1,2}([./-])[0-9]{1,2}(?:\1[0-9]{2})?\.?|[0-9]{1,2} [а-яё]+(?: [0-9]{2})?", value):
        return invalid("date_missing_or_short_year", "ambiguous")
    else:
        return invalid("date_format_unrecognized", "ambiguous" if "/" in value or "-" in value else "unparseable")
    try:
        normalized = date(year, month, day).isoformat()
    except ValueError:
        return invalid("date_impossible")
    if normalized != text:
        transformations.append("date_iso8601")
    return Parsed(normalized)


def normalize_plate(text, transformations):
    compact = re.sub(r"[ .-]", "", text.upper())
    plate = compact.translate(PLATE_MAP)
    if PLATE_PATTERN.fullmatch(plate):
        if compact != text:
            transformations.append("plate_case_and_separators")
        if plate != compact:
            transformations.append("plate_latin_lookalikes")
        if plate[1:4] == "000" or int(plate[6:]) == 0:
            return invalid("plate_invalid_passenger_format")
        return Parsed(plate)
    if re.fullmatch(r"[^\W\d_][0-9]{3}[^\W\d_]{2}[0-9]{2,3}", plate):
        return invalid("plate_invalid_passenger_format")
    if len(plate) in (8, 9):
        letters = {0, 4, 5}
        fixed = "".join("О" if c == "0" and i in letters else "0" if c == "О" and i not in letters else c
                        for i, c in enumerate(plate))
        if (sum(a != b for a, b in zip(plate, fixed)) == 1 and PLATE_PATTERN.fullmatch(fixed)
                and fixed[1:4] != "000" and int(fixed[6:]) != 0):
            return Parsed(status="ambiguous", warning="plate_ambiguous_glyph", suggested=fixed)
    return invalid("plate_unsupported_format", "unsupported")


def number(text):
    if len(text) > 40:
        return None, "number_too_long"
    if text.startswith(("-", "−")):
        return None, "negative_number"
    plain = r"(?:[0-9]+|[0-9]{1,3}(?: [0-9]{3})+|[0-9]{1,3}(?:['’][0-9]{3})+)"
    if re.fullmatch(r"[0-9]{1,3}([.,])[0-9]{3}(?:\1[0-9]{3})+", text):
        digits = re.sub(r"[.,]", "", text)
        return (Decimal(digits), None) if len(digits) <= 18 else (None, "number_too_long")
    grouped = re.fullmatch(r"([0-9]{1,3}(?:\.[0-9]{3})+),([0-9]+)|([0-9]{1,3}(?:,[0-9]{3})+)\.([0-9]+)", text)
    if grouped:
        a, b, c, d = grouped.groups()
        digits = (a or c).replace(".", "").replace(",", "")
        numeric = digits + "." + (b or d)
        return (Decimal(numeric), None) if len(digits + (b or d)) <= 18 else (None, "number_too_long")
    match = re.fullmatch(rf"({plain})(?:([.,])([0-9]+))?", text)
    if not match:
        return None, "number_format_unrecognized"
    before, _, after = match.groups()
    if after and len(after) == 3 and before.isascii() and before.isdigit() and 1 <= len(before) <= 3:
        return None, "number_separator_ambiguous"
    digits = re.sub(r"[ '’]", "", before)
    if len(digits + (after or "")) > 18:
        return None, "number_too_long"
    return Decimal(digits + ("." + after if after else "")), None


def normalize_km(text, transformations, whole):
    stripped = re.sub(r" *(?:км\.?|km)$", "", text, flags=re.IGNORECASE)
    value, issue = number(stripped)
    if issue:
        return invalid(issue, "ambiguous" if issue == "number_separator_ambiguous" else "unparseable")
    if whole and value != value.to_integral_value():
        return invalid("fractional_odometer")
    if stripped != text:
        transformations.append("km_unit_removed")
    parsed = int(value) if whole else format(value, "f")
    if str(parsed) != stripped:
        transformations.append("canonical_decimal_notation")
    return Parsed(parsed)


def normalize_time(text, transformations):
    match = re.fullmatch(r"([0-9]{1,2})\s*[:.]\s*([0-9]{2})", text)
    if not match:
        return invalid("time_minutes_missing_or_ambiguous", "ambiguous") if re.fullmatch(
            r"[0-9]{1,4}(?:[:.][0-9])?", text) else invalid("time_format_unrecognized")
    hour, minutes = map(int, match.groups())
    if hour > 23 or minutes > 59:
        return invalid("time_out_of_range")
    value = f"{hour:02}:{minutes:02}"
    if value != text:
        transformations.append("time_hour_minute")
    return Parsed(value)


def normalize_duration(text, transformations):
    hours = r"(?:ч\.?|час|часа|часов|h)"
    minutes = r"(?:мин\.?|минута|минуты|минут|min)"
    clock = re.fullmatch(r"([0-9]{1,8})\s*:\s*([0-9]{2})", text)
    explicit = re.fullmatch(rf"([0-9]{{1,8}})\s*{hours}\s*([0-9]{{1,2}})\s*{minutes}", text, re.IGNORECASE)
    only_hours = re.fullmatch(rf"([0-9]{{1,8}}(?:[.,][0-9]{{1,8}})?)\s*{hours}", text, re.IGNORECASE)
    only_minutes = re.fullmatch(rf"([0-9]{{1,8}})\s*{minutes}", text, re.IGNORECASE)
    if clock or explicit:
        h, m = map(int, (clock or explicit).groups())
        if m > 59:
            return invalid("duration_minutes_out_of_range")
        value = Decimal(60*h + m)
    elif only_hours:
        value = Decimal(only_hours[1].replace(",", "."))*60
    elif only_minutes:
        value = Decimal(only_minutes[1])
    elif re.fullmatch(r"[0-9]{1,8}", text):
        value = Decimal(text)*60
    else:
        return invalid("duration_units_ambiguous", "ambiguous") if re.fullmatch(
            r"[0-9]+[.,][0-9]+", text) else invalid("duration_format_unrecognized")
    transformations.append("duration_to_minutes")
    return Parsed(int(value) if value == value.to_integral_value() else format(value, "f"))


class NormalizationEngine:
    def __init__(self):
        self.classes = canonical_classes()

    def normalize(self, recognition):
        class_id = recognition["class_id"]
        if type(class_id) is not int or not 0 <= class_id < len(self.classes):
            raise ValueError("Invalid recognition class ID")
        class_name = self.classes[class_id]
        if recognition["class_name"] != class_name:
            raise ValueError("Recognition class does not match canonical schema")
        raw = recognition["raw_text"]
        if raw is not None and not isinstance(raw, str):
            raise ValueError("Expected raw Unicode text or null")
        transforms = []
        recognition_status = recognition["recognition_status"]
        if recognition_status in {"failed", "not_processed"} or raw is None:
            result = invalid("recognition_unavailable", "not_processed")
        elif raw == "":
            result = invalid("empty_recognition_output", "no_text_returned")
        elif recognition_status == "suspicious_text" or not has_letters_or_digits(raw):
            result = invalid("text_without_letters_or_digits", "suspicious_text")
        else:
            result = self.parse_text(class_name, raw, transforms)
        return Normalization("normalization:" + recognition["recognition_id"], recognition["recognition_id"],
                             recognition["detection_id"], class_id, class_name, raw, result.value, result.suggested,
                             VALUE_TYPES[class_id], result.status, tuple(transforms),
                             (result.warning,) if result.warning else ())

    @staticmethod
    def parse_text(name, raw, transforms):
        if not has_letters_or_digits(raw):
            return invalid("text_without_letters_or_digits", "suspicious_text")
        nfc = unicodedata.normalize("NFC", raw)
        if nfc != raw:
            transforms.append("unicode_nfc")
        text = " ".join(nfc.split())
        if text != nfc:
            transforms.append("whitespace_collapsed")
        if name == "doc_date":
            return normalize_date(text, transforms)
        if name == "vehicle_plate":
            return normalize_plate(text, transforms)
        if name in {"odometer_start", "odometer_end", "distance_km"}:
            return normalize_km(text, transforms, name != "distance_km")
        if name in {"departure_time", "return_time"}:
            return normalize_time(text, transforms)
        if name == "working_hours":
            return normalize_duration(text, transforms)
        return Parsed(text)
