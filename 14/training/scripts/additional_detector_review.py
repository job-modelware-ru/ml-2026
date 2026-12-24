import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
import tempfile

import cv2

from app.ml.page_classifier import PageReference
from app.ml.page_model import load_page_model
from app.ml.preprocessing import grayscale
from training.dataset.format import read_json, write_json
from training.scripts.compare_detector_runs import (RUN_NAMES, evaluate_one, fraction, localization,
                                                    size)
from training.scripts.detector_data import CLASS_NAMES, audit_dataset
from training.scripts.report_detector import compare, intersection_over_union
from training.scripts.train_detector import offline_ultralytics
from training.scripts.additional_review_html import write_review_html


THRESHOLDS = (0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
PROBLEM_CLASSES = ("driver_name", "vehicle_plate", "distance_km")


def expected_by_side(train):
    observed = {side: set() for side in ("front", "back")}
    for row in train:
        if row["page_type"] in observed:
            observed[row["page_type"]].update(f["class_name"] for f in row["fields"])
    # These fields occur on actual reverse-side forms.
    observed["back"].update(("doc_date", "vehicle_model"))
    return observed


def annotated_predictions(page, threshold, page_type, expected):
    suspects = expected.get(page_type)
    return [{**p, "unexpected_class": suspects is not None and p["class_name"] not in suspects}
            for p in page["predictions"] if p["confidence"] >= threshold]


def score_pages(pages, images, threshold, page_types, expected, policy="A"):
    match_count = fp = fn = warnings = removed = 0
    classes, records, locals_ = set(), [], []
    for page, image, page_type in zip(pages, images, page_types, strict=True):
        flagged = annotated_predictions(page, threshold, page_type, expected)
        if policy != "A":
            warnings += sum(p["unexpected_class"] for p in flagged)
        predictions = [p for p in flagged if policy != "C" or not p["unexpected_class"]]
        removed += len(flagged) - len(predictions)
        matched, missed = compare(page["fields"], predictions)
        fp += sum(p["status"] == "false_positive" for p in matched)
        fn += len(missed)
        for box in matched:
            if box["status"] == "matched":
                match_count += 1
                classes.add(box["class_name"])
                box["localization"] = localization(page["fields"], box, image)
                locals_.append({"iou": box["iou"], **box["localization"]})
        records.append({"predictions": matched, "missed": missed,
                        "flagged_candidates": flagged if policy != "A" else []})
    precision = fraction(match_count, match_count + fp)
    recall = fraction(match_count, match_count + fn)
    return {
        "tp": match_count, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
        "f1": fraction(2 * precision * recall, precision + recall),
        "found_classes": len(classes), "classes": sorted(classes),
        "mean_coverage": mean(loc["reference_coverage"] for loc in locals_) if locals_ else None,
        "mean_iou": mean(loc["iou"] for loc in locals_) if locals_ else None,
        "mean_area_ratio": mean(loc["area_ratio"] for loc in locals_) if locals_ else None,
        "possibly_clipped": sum(loc["possible_text_clipping"] for loc in locals_),
        "neighbor_spill_matches": sum(bool(loc["neighbor_spill"]) for loc in locals_),
        "warnings": warnings, "removed_in_simulation": removed,
    }, records


def class_evidence(pages, name):
    candidates = [p for row in pages for p in row["predictions"] if p["class_name"] == name]
    evidence = []
    for i, row in enumerate(pages, 1):
        for field in (f for f in row["fields"] if f["class_name"] == name):
            scores = [(intersection_over_union(field["bbox_xyxy"], p["bbox_xyxy"]), p)
                      for p in row["predictions"]]
            true_class = [(iou, p) for iou, p in scores if p["class_name"] == name]
            best_any = max(scores, key=lambda x: x[0], default=(0.0, None))
            right_iou = max((iou for iou, _ in true_class), default=0.0)
            wrong_overlaps = [p for iou, p in scores if iou >= 0.5 and p["class_name"] != name]
            qualified = [p["confidence"] for iou, p in true_class if iou >= 0.5]
            evidence.append({
                "page": i, "filled": field["filled"],
                "max_confidence_same_class_on_page": max((p["confidence"] for _, p in true_class), default=None),
                "max_confidence_same_class_iou_ge_0.5": max(qualified, default=None),
                "max_iou_same_class": right_iou, "max_iou_any": best_any[0],
                "best_overlap_class": best_any[1]["class_name"] if best_any[0] > 0 else None,
                "wrong_class_overlaps_iou_ge_0.5": sorted({p["class_name"] for p in wrong_overlaps}),
            })
    return {"candidate_count_at_0.001": len(candidates),
            "max_confidence_any_validation_page": max((p["confidence"] for p in candidates), default=None),
            "reference_fields": evidence}


def field_sizes(rows):
    sizes = defaultdict(list)
    for row in rows:
        if row["split"] not in ("train", "val"):
            continue
        for f in row["fields"]:
            if f["class_name"] in PROBLEM_CLASSES:
                x0, y0, x1, y1 = f["bbox_xyxy"]
                sizes[row["split"], f["class_name"], f["state"]].append((x1-x0, y1-y0, size(f["bbox_xyxy"])))
    output = defaultdict(dict)
    for (split, name, state), values in sorted(sizes.items()):
        output[f"{split}/{name}"][state] = {
            "count": len(values),
            **{metric: dict(min=min(v), median=median(v), max=max(v))
               for metric, v in zip(("width", "height", "area"), zip(*values), strict=True)}}
    return dict(output)


def run(dataset, experiment, page_model):
    destination = experiment / "additional-review"
    if destination.exists():
        raise ValueError("Additional review already exists")
    offline_ultralytics()
    rows, audit = audit_dataset(dataset, inspect_test=False)
    val = [row for row in rows if row["split"] == "val"]
    train = [row for row in rows if row["split"] == "train"]
    expected = expected_by_side(train)
    classifier = load_page_model(page_model)
    images = []
    classifications = []
    for row in val:
        bgr = cv2.imread(str(dataset / row["image"]))
        if bgr is None:
            raise ValueError("Cannot decode validation page")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images.append(grayscale(rgb))
        page = PageReference(row["document"], row["sample_id"], row["page_number"])
        classifications.append(asdict(classifier.classify(page, rgb)) | {"reference_type": row["page_type"]})
    roles = [p["page_type"] for p in classifications]
    relevant = dict(RUN_NAMES)
    e3 = experiment / "e3-1536-v1/training.json"
    if e3.is_file() and read_json(e3)["status"] == "completed":
        relevant["e3"] = "e3-1536-v1"
    with tempfile.TemporaryDirectory(prefix=".additional-review-", dir=experiment) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        results, tables, evidence, panels, policies = {}, {}, {}, {}, {}
        for model, folder in relevant.items():
            results[model] = model_run = evaluate_one(dataset, experiment, model, val, audit,
                                                      folder_name=folder, artifact_dir=staged / model)
            tables[model] = {str(t): score_pages(model_run["pages"], images, t, roles, expected)[0]
                             for t in THRESHOLDS}
            evidence[model] = {name: class_evidence(model_run["pages"], name) for name in PROBLEM_CLASSES}
        selected = max(THRESHOLDS, key=lambda t: (tables["e2"][str(t)]["f1"], -t))
        compatible = all(row["page_type"] in expected and
                         {f["class_name"] for f in row["fields"]} <= expected[row["page_type"]]
                         and role in (row["page_type"], "unknown") for row, role in zip(val, roles, strict=True))
        for model in results:
            panels[model], policies[model] = {}, {}
            for threshold in dict.fromkeys((0.25, selected, 0.01, 0.001)):
                policies[model][str(threshold)] = {}
                for policy in ("A", "B", "C") if compatible else ("A", "B"):
                    summary, detail = score_pages(results[model]["pages"], images, threshold, roles, expected, policy)
                    policies[model][str(threshold)][policy] = summary
                    if policy == "B" and threshold in (0.25, selected):
                        panels[model][str(threshold)] = detail
        metadata = {"confidence_tables": tables, "preliminary_e2_threshold": selected,
                    "threshold_selection": "max_e2_f1_then_lowest_confidence",
                    "problem_classes": evidence, "size_by_split_class_state": field_sizes(rows),
                    "policies": policies, "expected_by_side": {k: sorted(v) for k, v in expected.items()},
                    "classifications": classifications, "hard_filter_simulated": compatible,
                    "matching": {"nms_iou": 0.7, "match_iou": 0.5, "inference_min_confidence": 0.001,
                                 "max_detections_per_image": 300},
                    "e3_probe": read_json(experiment / "e3-probe-1536-v1/training.json")}
        write_json(staged / "research.json", metadata)
        write_review_html(staged, dataset, results, metadata, panels)
        staged.rename(destination)
    print(f"Additional review complete; E2 threshold: {selected}; models: {', '.join(relevant)}")


def main():
    parser = argparse.ArgumentParser(description="Review detector confidence, page rules and E3 on validation")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--page-model", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.experiment, args.page_model)


if __name__ == "__main__":
    main()
