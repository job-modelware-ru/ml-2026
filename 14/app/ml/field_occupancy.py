from dataclasses import dataclass
from time import perf_counter
import unicodedata


def has_letters_or_digits(text):
    return any(unicodedata.category(char).startswith("L") or char.isdecimal() for char in text)


@dataclass(frozen=True)
class FieldOccupancy:
    crop_id: str | None
    occupancy_status: str
    method: str
    features: dict
    processing_time_ms: float
    warnings: tuple[str, ...]


class FieldOccupancyEstimator:
    def estimate(self, crop_id, raw_text):
        started = perf_counter()
        if raw_text is None:
            status, features, warnings = "unavailable", {}, ("occupancy_no_recognition",)
        else:
            has_value = has_letters_or_digits(raw_text)
            features = {"has_unicode_letters_or_digits": has_value}
            status = "likely_filled" if has_value else "uncertain"
            warnings = () if has_value else ("occupancy_value_not_established",)
        return FieldOccupancy(crop_id, status, "htr_unicode_evidence_v1", features,
                              (perf_counter()-started)*1000, warnings)
