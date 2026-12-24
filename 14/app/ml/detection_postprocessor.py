from collections import defaultdict

from app.ml.field_detector import PageDetections


EXPECTED = {
    "front": ("doc_date", "vehicle_model", "vehicle_plate", "odometer_start", "odometer_end",
              "departure_time", "return_time", "driver_name"),
    "back": ("working_hours",),
}
OPTIONAL = {"back": ("distance_km", "doc_date", "vehicle_model")}


def postprocess(page_type: str, result: PageDetections):
    observed = defaultdict(list)
    expected = EXPECTED.get(page_type, ())
    optional = OPTIONAL.get(page_type, ())
    warnings = []
    if page_type not in EXPECTED:
        warnings.append("unknown_page_type")
    for detection in result.detections:
        observed[detection.class_name].append(detection)
        if expected and detection.class_name not in expected + optional:
            detection.warnings.append("unexpected_class_for_page_type")
    fields = []
    for name in dict.fromkeys((*expected, *optional, *observed)):
        detections = observed[name]
        notes = []
        if not detections:
            state = "missing"
            if name in expected:
                notes.append("expected_field_not_detected" if result.status == "ready" else "detection_unavailable")
        elif len(detections) > 1:
            state = "ambiguous"
            notes.append("multiple_detections_same_class")
            for detection in detections:
                detection.warnings.append(notes[0])
        elif detections[0].confidence_group == "candidate":
            state = "candidate"
            notes.append("low_detection_confidence")
        else:
            state = "detected"
        fields.append({"class_name": name, "state": state, "expected": name in expected,
                       "optional": name in optional, "detection_ids": [d.detection_id for d in detections],
                       "warnings": notes})
    return fields, warnings
