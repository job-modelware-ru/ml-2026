from dataclasses import asdict, dataclass
import hashlib
import json
import math
from time import perf_counter

from app.ml.field_candidates import FieldCandidateResolver
from app.ml.manual_review import apply_corrections, readiness
from app.ml.normalization import VERSION
from app.ml.validation import ValidationEngine


@dataclass(frozen=True)
class ValidatedWaybill:
    source_document_id: str
    waybill_id: str
    page_ids: tuple[str, ...]
    grouping_status: str
    model_versions: dict
    fields: dict
    field_candidates: dict
    normalization_results: list
    validation_results: list
    validation_issues: list
    initial_validation_results: list
    field_review: dict
    corrections: list
    confirmation_readiness: dict
    processing_time_ms: float
    requires_manual_review: bool = True


def _unique(items, key):
    results = {}
    for row in items:
        identity = row[key]
        if not isinstance(identity, str) or not identity or identity in results:
            raise ValueError(f"Invalid or duplicate {key}")
        results[identity] = row
    return results


def validate_input(report):
    source = report["source_document_id"]
    if not isinstance(source, str) or not source or "text_model_status" not in report:
        raise ValueError("Expected a recognize-pdf result")
    if not report["pages"] or not report["groups"]:
        raise ValueError("Expected at least one PDF page and group")
    pages = _unique([p["classification"] for p in report["pages"]], "page_id")
    seen = set()
    recognition_seen = set()
    for page in report["pages"]:
        classification = page["classification"]
        if classification["source_document_id"] != source or classification["page_type"] not in {"front", "back", "unknown"}:
            raise ValueError("Page classification source mismatch")
        detections = _unique(page["detections"], "detection_id")
        recognitions = _unique(page["recognitions"], "detection_id")
        crops = _unique(page["crops"], "detection_id")
        rec_ids = _unique(page["recognitions"], "recognition_id")
        if (detections.keys() != recognitions.keys() or not crops.keys() <= detections.keys()
                or seen & detections.keys() or recognition_seen & rec_ids.keys()):
            raise ValueError("Candidate inventory is inconsistent")
        seen.update(detections.keys())
        recognition_seen.update(rec_ids.keys())
        for id_, detection in detections.items():
            if (detection["source_document_id"] != source or detection["page_id"] != classification["page_id"]
                    or detection["confidence_group"] not in {"primary", "candidate"}
                    or type(detection["confidence"]) not in {int, float}
                    or not 0 <= detection["confidence"] <= 1
                    or len(detection["bbox_xyxy"]) != 4 or not all(math.isfinite(x) for x in detection["bbox_xyxy"])):
                raise ValueError("Invalid detection provenance")
            recognition = recognitions[id_]
            confidence = recognition["recognition_confidence"]
            if (recognition["recognition_status"] not in {"recognized", "no_text_returned", "suspicious_text",
                                                          "failed", "not_processed"}
                    or recognition["occupancy_status"] not in {"likely_filled", "likely_empty", "uncertain", "unavailable"}
                    or confidence is not None and (type(confidence) not in {int, float} or not 0 <= confidence <= 1)):
                raise ValueError("Invalid recognition status or score")
    _unique(report["groups"], "waybill_id")
    grouped = [id_ for group in report["groups"] for id_ in group["page_ids"]]
    if len(grouped) != len(pages) or set(grouped) != pages.keys() or any(
        g["source_document_id"] != source or not g["page_ids"]
        or g["grouping_status"] not in {"complete", "ambiguous", "incomplete", "unknown"} for g in report["groups"]
    ):
        raise ValueError("Group membership is inconsistent")


def digest(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def build_validated(report, config, reference_date=None, contexts=None, previous=None, reason=None):
    started = perf_counter()
    validate_input(report)
    if contexts is None:
        contexts = {}
    if not isinstance(contexts, dict) or set(contexts) - {g["waybill_id"] for g in report["groups"]} or any(
        not isinstance(c, dict) for c in contexts.values()
    ):
        raise ValueError("Validation context must be keyed by an input waybill ID")
    resolver = FieldCandidateResolver()
    engine = ValidationEngine(config, reference_date)
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("Validation reason cannot be blank")
    base = {"recognition_sha256": digest(report), "configuration_sha256": digest(config),
            "configuration_version": config["version"],
            "reference_date": reference_date.isoformat() if reference_date else None}
    automatic_id = digest({**base, "context_sha256": digest({}), "previous_run_id": None, "reason": "initial_automatic"})
    previous_id = None
    previous_groups = {}
    if previous is not None:
        prior_run = previous["validation_run"]
        if prior_run["recognition_sha256"] != base["recognition_sha256"]:
            raise ValueError("Previous validation references a different recognition result")
        previous_id = prior_run["run_id"]
        automatic_id = prior_run["initial_automatic_run_id"]
        previous_groups = _unique(previous["waybills"], "waybill_id")
        if previous_groups.keys() != {g["waybill_id"] for g in report["groups"]}:
            raise ValueError("Previous validation has different logical waybills")
    run = {**base, "context_sha256": digest(contexts), "previous_run_id": previous_id,
           "reason": reason or ("review_revalidation" if contexts or previous else "initial_automatic")}
    run = {**run, "run_id": digest(run), "initial_automatic_run_id": automatic_id}
    pages = {p["classification"]["page_id"]: p for p in report["pages"]}
    results = []
    correction_ids = set()
    for group in report["groups"]:
        group_started = perf_counter()
        group_pages = [pages[id_] for id_ in group["page_ids"]]
        fields, candidates = resolver.resolve(group_pages)
        normalization_rows = [c["normalization"] for rows in candidates.values() for c in rows]
        context = contexts.get(group["waybill_id"], {})
        current, corrections = apply_corrections(group["waybill_id"], fields, candidates, resolver.normalizer, context)
        used_ids = {event["correction_id"] for event in corrections}
        if correction_ids & used_ids:
            raise ValueError("Duplicate correction ID across waybills")
        correction_ids.update(used_ids)
        if previous is not None:
            prior_corrections = previous_groups[group["waybill_id"]]["corrections"]
            if corrections[:len(prior_corrections)] != prior_corrections:
                raise ValueError("Revalidation cannot discard or rewrite correction history")
        rules = engine.validate(group, group_pages, fields, candidates, context, current)
        initial = rules
        if previous is not None:
            initial = previous_groups[group["waybill_id"]]["initial_validation_results"]
        elif context:
            initial_fields, _ = apply_corrections(group["waybill_id"], fields, candidates, resolver.normalizer, {})
            initial = engine.validate(group, group_pages, fields, candidates, {}, initial_fields)
        approval = readiness(fields, candidates, current, config["rules"]["V007"]["required_fields"], rules, context)
        record = ValidatedWaybill(group["source_document_id"], group["waybill_id"], tuple(group["page_ids"]),
                                 group["grouping_status"], {
                                     "page_classifier": sorted({p["classification"]["model_version"] for p in group_pages}),
                                     "field_detector": report["model_version"],
                                     "text_recognizer": sorted({r["model_version"] for p in group_pages for r in p["recognitions"]}),
                                     "normalization": VERSION, "validation": config["version"],
                                 }, {k: asdict(v) for k, v in fields.items()}, candidates, normalization_rows,
                                 rules, [r for r in rules if r["status"] in {"warning", "failed"}],
                                 initial, current, corrections, approval,
                                 (perf_counter()-group_started)*1000)
        results.append(asdict(record))
    result = {"schema_version": "waybill-validation-v1", "source_document_id": report["source_document_id"],
              "status": "experimental", "requires_manual_review": True,
              "reference_date": reference_date.isoformat() if reference_date else None,
              "processing_time_ms": (perf_counter()-started)*1000, "waybills": results,
              "validation_run": run,
              "technical_status": {k: report[k] for k in ("page_model_status", "field_model_status", "text_model_status")},
              "upstream_processing_time_ms": report["processing_time_ms"]}
    json.dumps(result, allow_nan=False, ensure_ascii=False)
    return result


def encode(result):
    return json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
