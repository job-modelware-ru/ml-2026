"""Frozen stage 12 scoring. All inputs are local stage artifacts."""
from collections import Counter
from decimal import Decimal
from statistics import median

import numpy as np
from ultralytics.utils.metrics import compute_ap

from app.ml.normalization import NormalizationEngine
from training.scripts.detector_data import CLASS_NAMES
from training.scripts.ocr_baseline import prediction, summary
from training.scripts.report_detector import compare, intersection_over_union


CUTS = {"primary": .15, "all": .01}
IOU_STEPS = [i / 100 for i in range(50, 100, 5)]


def ratio(a, b):
    return a / b if b else None


def measures(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def page_scores(rows, timings):
    labels = ["front", "back", "unknown"]
    matrix = [[sum(ref == expected and obs == returned for ref, obs in rows) for returned in labels]
              for expected in labels]
    classes = {}
    for i, name in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(row[i] for row in matrix) - tp
        fn = sum(matrix[i]) - tp
        classes[name] = {**measures(tp, fp, fn), "support": sum(matrix[i])}
    return {"labels": labels, "matrix": matrix, "by_class": classes,
            "accuracy": ratio(sum(matrix[i][i] for i in range(3)), len(rows)), "pages": len(rows),
            "macro_f1": float(np.mean([m["f1"] for m in classes.values() if m["support"]])),
            "unknown_predictions": sum(v == "unknown" for _, v in rows),
            "milliseconds": timings, "median_ms": median(timings)}


def at_iou(fields, detections, threshold):
    """Same stable confidence order, same-class maximum IoU and index tie break as compare."""
    if threshold == .50:
        pairs, missed = compare(fields, detections)
        return [(p, p["matched_field"] is not None) for p in pairs], missed
    unused = set(range(len(fields)))
    scored = []
    for detection in sorted(detections, key=lambda d: -d["confidence"]):
        best, index = max(((intersection_over_union(detection["bbox_xyxy"], fields[i]["bbox_xyxy"]), i)
                           for i in sorted(unused) if fields[i]["class_id"] == detection["class_id"]),
                          default=(0.0, None))
        hit = index is not None and best >= threshold
        if hit:
            unused.remove(index)
        scored.append((detection, hit))
    return scored, sorted(unused)


def detection_scores(pages, cutoff):
    ranked_by_iou = []
    for iou in IOU_STEPS:
        ranked = [pair for fields, rows in pages for pair in at_iou(
            fields, [d for d in rows if d["confidence"] >= cutoff], iou)[0]]
        ranked_by_iou.append(sorted(ranked, key=lambda p: -p[0]["confidence"]))
    expected = Counter(f["class_id"] for fields, _ in pages for f in fields)
    by_class = {}
    for i, name in enumerate(CLASS_NAMES):
        actual = expected[i]
        sequences = [np.array([hit for d, hit in rows if d["class_id"] == i], dtype=int)
                     for rows in ranked_by_iou]
        tp = int(sequences[0].sum())
        ap = []
        if actual:
            for hits in sequences:
                cumulative = hits.cumsum()
                ap.append(float(compute_ap(cumulative / actual, cumulative / np.arange(1, len(hits) + 1))[0])
                          if cumulative.size and cumulative[-1] else 0.0)
        by_class[name] = {**measures(tp, len(sequences[0])-tp, actual-tp), "support": actual,
                          "ap50": ap[0] if ap else None, "ap50_95": float(np.mean(ap)) if ap else None}
    totals = [sum(v[key] for v in by_class.values()) for key in ("tp", "fp", "fn")]
    return {**measures(*totals), "confidence_cutoff": cutoff, "by_class": by_class,
            **{"m" + key: float(np.mean([v[key] for v in by_class.values() if v[key] is not None]))
               for key in ("ap50", "ap50_95")}}


def coverage(box, reference):
    x0, y0, x1, y1 = reference
    covered = max(0, min(x1, box[2]) - max(x0, box[0])) * max(0, min(y1, box[3]) - max(y0, box[1]))
    return covered / ((x1 - x0) * (y1 - y0))


def crop_score(crop, fields, idx, matching_iou, pixels_agree):
    box = crop["crop_bbox_xyxy"]
    fraction = coverage(box, fields[idx]["bbox_xyxy"])
    overlap = max((coverage(box, f["bbox_xyxy"]) for j, f in enumerate(fields) if j != idx), default=0.0)
    return {"iou": matching_iou, "coverage": fraction, "risk_below_95": fraction < .95,
            "neighbor_coverage": overlap, "pixels_agree": pixels_agree}


def crop_summary(rows):
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "median_iou": median(r["iou"] for r in rows),
            "median_coverage": median(r["coverage"] for r in rows),
            "min_coverage": min(r["coverage"] for r in rows),
            "below_95": sum(r["risk_below_95"] for r in rows),
            "with_neighbor_overlap": sum(r["neighbor_coverage"] > 0 for r in rows),
            "max_neighbor_overlap": max(r["neighbor_coverage"] for r in rows),
            "pixel_agreement": sum(r["pixels_agree"] for r in rows)}


def as_ocr(recognition=None, absent=False):
    if absent or recognition is None:
        return {"text": "", "status": "missing", "time_ms": None}
    text = recognition["raw_text"] or ""
    status = recognition["recognition_status"]
    return {"text": text, "status": "error" if status in {"failed", "not_processed"} else ("ok" if text else "empty"),
            "time_ms": recognition["processing_time_ms"]}


def normalize_reference(field):
    if not field["transcription"]:
        return None
    parsed = NormalizationEngine.parse_text(field["class_name"], field["transcription"], [])
    return parsed.value if parsed.status == "normalized" else None


def equivalent(field, a, b):
    if a is None or b is None:
        return False
    if field["class_name"] in {"distance_km", "working_hours"}:
        return Decimal(a) == Decimal(b)
    return a == b


def quality(rows):
    """Rows hold an expected field, raw result and actual typed decision."""
    scored = [(r["field"], prediction(r["raw"], r["field"]["transcription"])) for r in rows]
    metrics = summary(scored)
    typed_count = 0
    typed_support = 0
    raw_typed_gain = 0
    for row in rows:
        expected = normalize_reference(row["field"])
        typed_support += expected is not None
        row["typed_match"] = equivalent(row["field"], row["typed"], expected)
        typed_count += row["typed_match"]
        raw_typed_gain += row["typed_match"] and row["raw"]["text"] != row["field"]["transcription"]
    for name in CLASS_NAMES:
        domain = [r for r in rows if r["field"]["class_name"] == name]
        stats = metrics["by_class"][name]
        support = sum(normalize_reference(r["field"]) is not None for r in domain)
        hit = sum(r["typed_match"] for r in domain)
        stats.update(typed_correct=hit, typed_reference_available=support, typed_accuracy=ratio(hit, support),
                     typed_correct_over_all=ratio(hit, len(domain)))
    return {**metrics, "typed_reference_available": typed_support, "typed_correct": typed_count,
            "typed_accuracy": ratio(typed_count, typed_support), "typed_correct_over_all": ratio(typed_count, len(rows)),
            "raw_to_typed_gain": raw_typed_gain,
            "normalization_states": dict(Counter(r["normalization"] for r in rows)),
            "proposed": sum(r["typed"] is not None for r in rows),
            "typed_field_recall": ratio(sum(r["typed"] is not None for r in rows), len(rows))}
