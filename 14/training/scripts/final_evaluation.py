"""Run the frozen independent evaluation in the stage 10 GPU image, without network."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
import gc
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from app.ml.field_cropper import FieldCropper
from app.ml.field_detector import DetectionConfig
from app.ml.normalization import NormalizationEngine
from app.ml.validation import ValidationEngine, load_config
from app.worker import detection
from app.worker.validation import build_validated
from training.dataset.format import pixel_sha256, read_json, read_rows, sha256, write_json
from training.scripts.detector_data import CLASS_NAMES, audit_dataset
from training.scripts.final_metrics import (CUTS, as_ocr, crop_score, crop_summary, detection_scores,
                                            equivalent, page_scores, quality)
from training.scripts.ocr_baseline import EasyOCRExperiment, exact_crop, image_rgb, save_image
from training.scripts.report_detector import compare, intersection_over_union


MODELS = Path("/srv/waybill/models")
DATASET = Path("/dataset/waybill-v1")
OUTPUT = Path("/evaluation")
HISTORY = Path("/history")


def frozen_release():
    release = OUTPUT / "release-lock.json"
    assert sha256(release) == (OUTPUT / "release-lock.sha256").read_text().split()[0]
    lock = read_json(release)
    assert lock["class_order"] == list(CLASS_NAMES)
    assert sha256(OUTPUT / "protocol.md") == lock["hashes"]["docs/final-evaluation.md"]
    for name in ("manifest.jsonl", "split_manifest.json", "checksums.sha256", "data.yaml"):
        assert sha256(DATASET / name) == lock["hashes"][f"data/datasets/waybill-v1/{name}"]
    for item in lock["models"]:
        expected, path = item.split(maxsplit=1)
        assert sha256(Path(path)) == expected
    for name, digest in lock["easyocr"].items():
        assert sha256(Path("/easyocr") / name) == digest
    assert sha256(HISTORY / "ocr-baseline/metadata.json") == lock["hashes"]["data/experiments/ocr-baseline/metadata.json"]
    assert DetectionConfig() == DetectionConfig(.01, .15, .70, 1280, 300)
    assert FieldCropper() == FieldCropper(.04, .08)
    return lock


def run_pdf(path, destination, loaded=None):
    timings = defaultdict(float)
    start = perf_counter()
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    page_bundle = MODELS / "page-classification/hog-gray-pooled-c0.1-v1"
    det_bundle = MODELS / "field-detection/waybill-detector-v1"
    htr_bundle = MODELS / "text-recognition/waybill-htr-v1"
    if loaded is None:
        load_start = perf_counter()
        loaded = detection.load_models(page_bundle, det_bundle, htr_bundle, DetectionConfig())
        timings["loading_models_ms"] = (perf_counter()-load_start)*1000
    pre_peak = torch.cuda.max_memory_reserved()

    def timed(function, name):
        def measured(*args, **kwargs):
            begin = perf_counter()
            result = function(*args, **kwargs)
            timings[name] += (perf_counter()-begin)*1000
            return result
        return measured

    with ExitStack() as stack:
        stack.enter_context(patch.object(detection, "render_page", timed(detection.render_page, "render_rgb_ms")))
        stack.enter_context(patch.object(NormalizationEngine, "normalize",
                                         timed(NormalizationEngine.normalize, "normalization_ms")))
        stack.enter_context(patch.object(ValidationEngine, "validate",
                                         timed(ValidationEngine.validate, "rules_ms")))
        validated = detection.detect_pdf(path, page_bundle, det_bundle, destination, htr_directory=htr_bundle,
                                         validation_run=lambda raw: build_validated(raw, load_config()),
                                         models=loaded, keep_page_images=True)
    raw = read_json(destination / "result.json")
    assert raw["cuda_models_resident"] and all(raw[k] == "ready" for k in (
        "page_model_status", "field_model_status", "text_model_status"))
    assert all(p["detector_status"] == "ready" for p in raw["pages"])
    timings.update(complete_ms=(perf_counter()-start)*1000, validation_and_resolver_ms=validated["processing_time_ms"],
                   classifier_ms=sum(p["classification"]["processing_time_ms"] for p in raw["pages"]),
                   detection_ms=sum(p["detector_time_ms"] for p in raw["pages"]),
                   htr_ms=sum(r["processing_time_ms"] for p in raw["pages"] for r in p["recognitions"]),
                   peak_reserved_bytes=max(pre_peak, raw["cuda_peak_reserved_bytes"]),
                   peak_allocated_bytes=raw["cuda_peak_allocated_bytes"],
                   linux_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw, validated, loaded, dict(timings)


def evaluated_row(field, raw, normalized=None):
    return {"field": field, "raw": raw, "typed": normalized["normalized_value"] if normalized else None,
            "normalization": normalized["normalization_status"] if normalized else "absent"}


def normalize(field, raw):
    name = field["class_name"]
    data = {"class_id": field["class_id"], "class_name": name, "raw_text": raw["text"],
            "recognition_status": "recognized" if raw["text"] else
            "not_processed" if raw["status"] in {"missing", "error"} else "no_text_returned",
            "recognition_id": "recognition:evaluation", "detection_id": "evaluation"}
    return asdict(NormalizationEngine().normalize(data))


def group_inventory(groups, ids):
    members = [p for group in groups for p in group["page_ids"]]
    return {"input_pages": len(ids), "grouped_pages": len(members), "same_order": members == ids,
            "missing_pages": len(set(ids)-set(members)), "duplicated_pages": len(members)-len(set(members)),
            "groups": len(groups), "status_counts": dict(Counter(g["grouping_status"] for g in groups)),
            "group_page_counts": [len(g["page_ids"]) for g in groups],
            "warnings": sorted({(w["code"], w["reason"]) for g in groups for w in g["warnings"]}),
            "independent_pair_reference": False}


def easy_run(evidence):
    started = perf_counter()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    engine = EasyOCRExperiment(Path("/easyocr"))
    allow = read_json(HISTORY / "ocr-baseline/metadata.json")["effective_allowlists"]
    for row in evidence:
        for entries in (row["references"], row["predictions"]):
            for entry in entries:
                if entry.get("image"):
                    result = engine.recognize(image_rgb(OUTPUT / entry["image"]), "recognize",
                                              allow.get(entry["class_name"]))
                    entry["easy"] = {k: result[k] for k in ("text", "status", "time_ms")}
    return {"elapsed_ms": (perf_counter()-started)*1000, "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def prepare_evidence(test, raw, validated, recognizer):
    by_page = {p["classification"]["page_index"]: p for p in raw["pages"]}
    by_detection = {c["candidate_id"]: c for w in validated["waybills"] for cs in w["field_candidates"].values() for c in cs}
    expected = []
    torch.cuda.reset_peak_memory_stats()
    for page in test:
        number = page["page_number"]
        observed = by_page[number]
        image = OUTPUT / "test" / observed["image"]
        rgb = image_rgb(image)
        h, w = rgb.shape[:2]
        assert (w, h) == (page["width"], page["height"])
        assert pixel_sha256(w, h, rgb.tobytes()) == page["pixel_sha256"]
        refs = []
        for i, field in enumerate(page["fields"], 1):
            pixels, box = exact_crop(rgb, field["bbox_xyxy"])
            relative = f"manual/p{number:02d}-{i:02d}.png"
            if (OUTPUT / relative).is_file():
                assert np.array_equal(image_rgb(OUTPUT / relative), pixels)
            else:
                save_image(OUTPUT / relative, pixels)
            source = SimpleNamespace(detection_id=f"ref-{number}-{i}", page_id=observed["classification"]["page_id"],
                                     class_id=field["class_id"], class_name=field["class_name"])
            recognition = asdict(recognizer.recognize(source, "reference", pixels))
            refs.append({**field, "image": relative, "pixel_crop_bbox": box, "recognition": recognition})
        predictions = []
        for item in observed["detections"]:
            detail = by_detection[item["detection_id"]]
            crop = detail["crop"]
            relative = "test/" + crop["image"] if crop else None
            consistent = False
            if crop:
                left, top, right, bottom = crop["crop_bbox_xyxy"]
                consistent = np.array_equal(image_rgb(OUTPUT / relative), rgb[top:bottom, left:right])
            predictions.append({**item, "image": relative, "crop": crop, "pixels_agree": consistent,
                                "recognition": detail["recognition"], "normalization": detail["normalization"]})
        expected.append({"page_type": page["page_type"], "page_number": number, "width": w, "height": h,
                         "page_id": observed["classification"]["page_id"], "image": "test/" + observed["image"],
                         "classification": observed["classification"], "references": refs, "predictions": predictions})
    return expected, torch.cuda.max_memory_reserved()


def matching_evaluation(evidence, cutoff, engine):
    matched_rows, complete_rows, crops, errors, false_texts, missed_count = [], [], [], Counter(), 0, 0
    for page in evidence:
        fields = page["references"]
        candidates = [p for p in page["predictions"] if p["confidence"] >= cutoff]
        matched, missed = compare(fields, candidates)
        missed_count += len(missed)
        for match in matched:
            idx = match["matched_field"]
            output = as_ocr(match["recognition"]) if engine == "htr" else match.get("easy", as_ocr())
            if idx is None:
                false_texts += bool(output["text"])
                overlaps = [(intersection_over_union(match["bbox_xyxy"], f["bbox_xyxy"]), f["class_id"])
                            for f in fields]
                same = [value for value, cls in overlaps if cls == match["class_id"]]
                if max(same, default=0) >= .5:
                    errors["duplicate"] += 1
                elif max((value for value, cls in overlaps if cls != match["class_id"]), default=0) >= .5:
                    errors["wrong_class_overlap"] += 1
                elif max(same, default=0) > 0:
                    errors["insufficient_iou_same_class"] += 1
                else:
                    errors["no_same_class_overlap"] += 1
                continue
            field = fields[idx]
            normalized = match["normalization"] if engine == "htr" else normalize(field, output)
            matched_rows.append(evaluated_row(field, output, normalized))
            if match["crop"]:
                crops.append(crop_score(match["crop"], fields, idx, match["iou"], match["pixels_agree"]))
        complete_rows.extend(evaluated_row(fields[idx], as_ocr()) for idx in missed)
    complete_rows.extend(matched_rows)
    matching = quality(matched_rows)
    complete = quality(complete_rows)
    paired_errors = {"raw_mismatches": sum(r["raw"]["text"] != r["field"]["transcription"] for r in matched_rows),
                     "typed_mismatches": sum(not r["typed_match"] for r in matched_rows)}
    return {"matched": matching, "all_expected": complete, "fp_with_text": false_texts, "fp_types": dict(errors),
            "fn_expected": missed_count, "matched_error_evidence": paired_errors, "crop": crop_summary(crops)}


def resolver_quality(evidence, report):
    groups = {page: group for group in report["waybills"] for page in group["page_ids"]}
    rows, states, wrong_page = [], Counter(), 0
    for page in evidence:
        bill = groups[page["page_id"]]
        for field in page["references"]:
            name = field["class_name"]
            field_state = bill["fields"][name]["state"]
            effective = bill["field_review"][name]["effective_value"]
            states[field_state] += 1
            applicable = [p for p in page["predictions"] if p["class_name"] == name
                          and equivalent(field, p["normalization"]["normalized_value"], effective)]
            selected = max(applicable, key=lambda p:p["confidence"], default=None)
            wrong_page += effective is not None and selected is None
            item = evaluated_row(field, as_ocr(selected["recognition"] if selected else None),
                                 selected["normalization"] if selected else None)
            item["resolver_state"] = field_state
            item["group_effective"] = effective
            field["resolver"] = item["resolver_state"]
            field["resolver_typed"] = effective
            field["resolver_source_agrees"] = selected is not None
            rows.append(item)
    metrics = quality(rows)
    ambiguous = states["conflicting_values"] + states["multiple_candidates"]
    return {**metrics, "state_counts": dict(states), "ambiguous": ambiguous, "ambiguous_fraction": ambiguous/len(rows),
            "manual_input_fields": sum(row["group_effective"] is None for row in rows),
            "manual_input_fraction": sum(row["group_effective"] is None for row in rows)/len(rows),
            "with_value_on_other_page": wrong_page,
            "confirmed_pre_review": sum(v["confirmation_status"] == "confirmed" for w in report["waybills"]
                                        for v in w["field_review"].values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Score the preserved first inference and redo timings only.")
    args = parser.parse_args()
    lock = frozen_release()
    rows, audit = audit_dataset(DATASET)
    test = sorted((p for p in rows if p["split"] == "test"), key=lambda p:p["page_number"])
    truth = {row["sample_id"]: row["page_type"] for row in read_rows(DATASET / "page_classification/test.jsonl")}
    assert len(test) == 2 and len({p["document"] for p in test}) == 1
    assert {p["sample_id"]: p["page_type"] for p in test} == truth
    source_hash = test[0]["document"]
    matches = [p for p in Path("/pdf").glob("*.pdf") if sha256(p) == source_hash]
    assert len(matches) == 1
    metadata = {split: {"pages": sum(p["split"] == split for p in rows),
                        "pdfs": len({p["document"] for p in rows if p["split"] == split}),
                        "boxes": sum(len(p["fields"]) for p in rows if p["split"] == split),
                        "filled": sum(f["state"] == "filled" for p in rows if p["split"] == split for f in p["fields"])}
                for split in ("train", "val", "test")}
    assert torch.cuda.is_available()
    print("Release hashes and disjoint test lineage verified", flush=True)
    with TemporaryDirectory(prefix="timing-", dir=OUTPUT) as temp:
        if args.resume:
            raw = read_json(OUTPUT / "test/result.json")
            validated = read_json(OUTPUT / "test/validation.json")
            assert raw["source_document_id"] == "pdf-" + source_hash
            _, _, models, cold = run_pdf(matches[0], Path(temp) / "cold", None)
        else:
            raw, validated, models, cold = run_pdf(matches[0], OUTPUT / "test")
            print("Cold inference saved before operator review", flush=True)
        _, _, _, warm = run_pdf(matches[0], Path(temp) / "warm", models)
    evidence, reference_peak = prepare_evidence(test, raw, validated, models[1])
    del models
    easy_timing = easy_run(evidence)
    ocr, occupancy = {}, {}
    for name in ("htr", "easy"):
        ocr[name] = {}
        pairs = []
        for page in evidence:
            for field in page["references"]:
                rec = field["recognition"]
                raw_text = as_ocr(rec) if name == "htr" else field["easy"]
                pairs.append(evaluated_row(field, raw_text, normalize(field, raw_text)))
        ocr[name]["manual"] = quality(pairs)
        ocr[name]["manual_reference_crop_vram_reserved_bytes"] = reference_peak if name == "htr" else easy_timing["peak_reserved_bytes"]
        for mode, threshold in CUTS.items():
            ocr[name][mode] = matching_evaluation(evidence, threshold, name)
    for section, items in (("reference", [p for page in evidence for p in page["references"]]),
                           ("yolo_all", [p for page in evidence for p in page["predictions"]])):
        occupancy[section] = dict(Counter(p["recognition"]["occupancy_status"] for p in items))
    occupancy["filled_reference"] = metadata["test"]["filled"]
    occupancy["empty_reference"] = sum(f["state"] == "empty" for p in test for f in p["fields"])
    occupancy["empty_accuracy"] = None
    ids = [p["classification"]["page_id"] for p in evidence]
    metrics = {"release_sha256": sha256(OUTPUT / "release-lock.json"), "head": lock["git_head"],
               "splits": metadata, "dataset_audit": audit, "rgb_alignment": "pixel_exact",
               "classification": page_scores([(p["page_type"], p["classification"]["page_type"]) for p in evidence],
                                               [p["classification"]["processing_time_ms"] for p in evidence]),
               "grouping": group_inventory(raw["groups"], ids),
               "detection": {mode: detection_scores([(p["references"], p["predictions"]) for p in evidence], threshold)
                             for mode, threshold in CUTS.items()},
               "ocr": ocr, "occupancy": occupancy, "resolver": resolver_quality(evidence, validated),
               "validation": [{"readiness": bill["confirmation_readiness"],
                               "rules": [{k: rule[k] for k in ("rule_code", "status", "severity", "explanation")}
                                         for rule in bill["validation_results"]]} for bill in validated["waybills"]],
               "timings": {"cold": cold, "warm": warm, "timings_remeasured": args.resume, "easyocr": easy_timing,
                           "pipeline_artifacts_bytes": sum(p.stat().st_size for p in (OUTPUT / "test").rglob("*")
                                                           if p.is_file()),
                           "manual_crop_vram_reserve_bytes": reference_peak,
                           "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    write_json(OUTPUT / "summary.json", metrics)
    write_json(OUTPUT / "examples.json", evidence)
    print("Stage 12 aggregate metrics written", flush=True)


if __name__ == "__main__":
    main()
