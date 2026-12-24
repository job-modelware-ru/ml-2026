from dataclasses import asdict, dataclass
from decimal import Decimal

from app.ml.normalization import NormalizationEngine


@dataclass(frozen=True)
class FieldResolution:
    class_id: int
    class_name: str
    state: str
    candidate_ids: tuple[str, ...]
    alternatives: tuple[str | int, ...]
    warnings: tuple[str, ...]
    requires_manual_review: bool = True


class FieldCandidateResolver:
    def __init__(self):
        self.normalizer = NormalizationEngine()

    def resolve(self, pages):
        by_class = {name: [] for name in self.normalizer.classes}
        for page in pages:
            crops = {row["detection_id"]: row for row in page["crops"]}
            recognitions = {row["detection_id"]: row for row in page["recognitions"]}
            for detection in page["detections"]:
                id_ = detection["detection_id"]
                recognition = recognitions[id_]
                crop = crops.get(id_)
                if (detection["class_id"] != recognition["class_id"]
                        or detection["class_name"] != recognition["class_name"]
                        or recognition["page_id"] != detection["page_id"]
                        or recognition["crop_id"] != (crop["crop_id"] if crop else None)):
                    raise ValueError("Inconsistent candidate provenance")
                normalized = self.normalizer.normalize(recognition)
                by_class[normalized.class_name].append({
                    "candidate_id": id_, "source_document_id": detection["source_document_id"],
                    "page_id": detection["page_id"], "page_type": page["classification"]["page_type"],
                    "detection": detection, "crop": crop, "recognition": recognition,
                    "normalization": asdict(normalized),
                })
        fields = {}
        for class_id, (name, candidates) in enumerate(by_class.items()):
            alternatives = {}
            for candidate in candidates:
                n = candidate["normalization"]
                if n["normalization_status"] == "normalized":
                    value = n["normalized_value"]
                    key = Decimal(value) if n["value_type"] in {"decimal_km", "duration_minutes"} else value
                    alternatives.setdefault(key, value)
            if not candidates:
                state = "missing"
            elif len(alternatives) > 1:
                state = "conflicting_values"
            elif not alternatives:
                state = "unresolved"
            elif len(candidates) == 1:
                state = "single_candidate"
            else:
                state = "multiple_candidates"
            fields[name] = FieldResolution(class_id, name, state, tuple(c["candidate_id"] for c in candidates),
                                           tuple(alternatives.values()), () if state == "single_candidate" else (state,))
        return fields, by_class


def provisional_value(field, candidates):
    """Provide an unconfirmed value only when detector provenance is unambiguous."""
    if field.state == "single_candidate" and candidates[0]["detection"]["confidence_group"] == "primary":
        return field.alternatives[0]
    if (field.class_name in {"doc_date", "vehicle_model"} and field.state == "multiple_candidates"
            and len(candidates) == 2 and len(field.alternatives) == 1
            and {c["page_type"] for c in candidates} == {"front", "back"}
            and all(c["normalization"]["normalization_status"] == "normalized"
                    and c["detection"]["confidence_group"] == "primary" for c in candidates)):
        return field.alternatives[0]
    return None


def unavailable_reason(field, candidates):
    if not candidates:
        return "missing_detection"
    if field.state == "conflicting_values":
        return "conflicting_candidates"
    if all(c["detection"]["confidence_group"] == "candidate" for c in candidates):
        return "candidate_only"
    statuses = {c["normalization"]["normalization_status"] for c in candidates}
    if "normalized" in statuses:
        return "unmet_precondition"
    if statuses <= {"not_processed", "no_text_returned"}:
        return "missing_recognition"
    if statuses & {"ambiguous", "suspicious_text"}:
        return "ambiguous_value"
    return "unparseable_value"
