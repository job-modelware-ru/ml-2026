import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import cv2
import numpy as np

from app.ml.page_classifier import (PAGE_TYPES, HogFeatures, HogSvm, OcrRules, PageClassifier,
                                    PagePrediction, PageReference, fit_svm, svm_predictions)
from app.ml.waybill_grouper import WaybillGrouper
from training.dataset.format import read_rows, sha256, write_json
from training.scripts.page_classification_report import write_report


def load_development_rows(dataset, partitions=("train", "val")):
    rows = {}
    for partition in partitions:
        for row in read_rows(dataset / "page_classification" / f"{partition}.jsonl"):
            if row["sample_id"] in rows or row["page_type"] not in ("front", "back"):
                raise ValueError("Invalid classification metadata")
            rows[row["sample_id"]] = (partition, row)
    samples = []
    for entry in read_rows(dataset / "manifest.jsonl"):
        if entry["split"] not in partitions:
            continue
        partition, label = rows.pop(entry["sample_id"])
        image = dataset / entry["image"]
        if (entry["split"] != partition or entry["origin"] != "real"
                or label["image"] != entry["image"] or label["page_type"] != entry["page_type"]
                or image.parent != dataset / "images" / partition
                or image.stem != entry["sample_id"] or sha256(image) != entry["image_sha256"]):
            raise ValueError("Classification image or metadata mismatch")
        samples.append({**entry, "reference": PageReference(entry["document"], entry["sample_id"],
                                                            entry["page_number"]),
                        "path": image})
    if rows:
        raise ValueError("Classification metadata lacks corresponding images")
    return samples


def metrics(expected, predictions):
    confusion = {actual: dict.fromkeys(PAGE_TYPES, 0) for actual in PAGE_TYPES}
    for actual, prediction in zip(expected, predictions, strict=True):
        confusion[actual][prediction.page_type] += 1
    by_type = {}
    for side in PAGE_TYPES:
        correct = confusion[side][side]
        support = sum(confusion[side].values())
        predicted = sum(row[side] for row in confusion.values())
        by_type[side] = {
            "support": support, "predicted": predicted,
            "precision": correct / predicted if predicted else None,
            "recall": correct / support if support else None,
            "f1": (2 * correct / (support + predicted)) if support else None,
        }
    known = [row for row in by_type.values() if row["support"]]
    return {
        "accuracy": sum(confusion[side][side] for side in PAGE_TYPES) / len(expected),
        "macro_precision": sum(row["precision"] or 0 for row in known) / len(known),
        "macro_recall": sum(row["recall"] for row in known) / len(known),
        "macro_f1": sum(row["f1"] for row in known) / len(known),
        "by_type": by_type, "confusion": confusion,
        "processing_median_ms": median(p.processing_time_ms for p in predictions),
        "processing_mean_ms": sum(p.processing_time_ms for p in predictions) / len(predictions),
    }


def apply_threshold(predictions, threshold):
    return [replace(p, page_type="unknown", warnings=(*p.warnings, "low_decision_score"))
            if p.page_type != "unknown" and p.decision_score < threshold else p for p in predictions]


def decoded(sample):
    image = cv2.imread(str(sample["path"]), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Development image cannot be decoded")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def hog_trials(samples, images, train, val):
    groups = sorted({samples[i]["group"] for i in train})
    if len(groups) < 2:
        raise ValueError("Group cross-validation requires at least two training groups")
    if set(groups) & {samples[i]["group"] for i in val}:
        raise ValueError("Training and validation groups overlap")
    labels = [row["page_type"] for row in samples]
    modes = (("gray", False), ("clahe", False), ("otsu", False), ("gray", True))
    for preprocessing, pool_blocks in modes:
        descriptor = HogFeatures(preprocessing, pool_blocks)
        features, times = [], []
        for image in images:
            start = perf_counter()
            features.append(descriptor.extract(image))
            times.append((perf_counter() - start) * 1000)

        def fit(indices, c):
            return fit_svm([features[i] for i in indices], [labels[i] for i in indices], c)

        for c in (0.1, 1.0, 10.0):
            variant = f"{preprocessing}-pooled" if pool_blocks else preprocessing
            identifier = f"hog-{variant}-c{c:g}-v1"
            out_of_fold = {}
            for group in groups:
                model = fit([i for i in train if samples[i]["group"] != group], c)
                for i in train:
                    if samples[i]["group"] != group:
                        continue
                    start = perf_counter()
                    [(side, margin)] = svm_predictions(model, [features[i]])
                    elapsed = times[i] + (perf_counter() - start) * 1000
                    ref = samples[i]["reference"]
                    out_of_fold[i] = PagePrediction(ref.source_document_id, ref.page_id, ref.page_index,
                                                    side, "hog_svm", identifier, margin, elapsed)
            # Conservative margin floor from correctly classified held-out training samples.
            correct = [p.decision_score for i, p in out_of_fold.items() if p.page_type == labels[i]]
            threshold = float(min(0.25, 0.5 * min(correct))) if correct else 0.25
            trained = fit(train, c)
            predictor = PageClassifier(HogSvm(descriptor, trained, identifier), threshold)
            dev_preds = apply_threshold([out_of_fold[i] for i in train], threshold)
            val_preds = [predictor.classify(samples[i]["reference"], images[i]) for i in val]
            yield {
                "id": identifier, "method": "hog_svm", "preprocessing": preprocessing,
                "pool_blocks": pool_blocks, "c": c,
                "decision_threshold": threshold, "train_estimate": "leave_one_group_out",
                "train": metrics([labels[i] for i in train], dev_preds),
                "val": metrics([labels[i] for i in val], val_preds),
            }, dev_preds, val_preds, trained


def ocr_trials(samples, images, train, val, model_dir, use_gpu):
    from easyocr import Reader

    reader = Reader(["ru", "en"], gpu=use_gpu, model_storage_directory=str(model_dir),
                    download_enabled=False, verbose=False)
    predictor = PageClassifier(OcrRules(reader), 0.0)
    predictions = [predictor.classify(row["reference"], image) for row, image in zip(samples, images, strict=True)]
    for threshold in (1.0, 2.0, 3.0):
        tagged = apply_threshold(predictions, threshold)
        train_preds, val_preds = [tagged[i] for i in train], [tagged[i] for i in val]
        yield {
            "id": f"ocr-rules-threshold-{threshold:g}-v1", "method": "ocr_rules",
            "decision_threshold": threshold, "gpu": use_gpu, "train_estimate": "fixed_heading_rules",
            "train": metrics([samples[i]["page_type"] for i in train], train_preds),
            "val": metrics([samples[i]["page_type"] for i in val], val_preds),
        }, train_preds, val_preds, None


def selection_key(trial):
    summary = trial[0]
    return (-summary["train"]["macro_f1"], -summary["val"]["macro_f1"],
            summary["method"] != "hog_svm", summary.get("preprocessing") != "gray",
            summary.get("pool_blocks", False), summary.get("c", 1.0),
            summary["decision_threshold"], summary["id"])


def evaluate(dataset, output, ocr_models=None, ocr_gpu=False):
    if output.exists():
        raise ValueError("Experiment directory already exists")
    cv2.setNumThreads(1)
    samples = load_development_rows(dataset)
    indices = {part: [i for i, s in enumerate(samples) if s["split"] == part] for part in ("train", "val")}
    images = [decoded(row) for row in samples]
    trials = list(hog_trials(samples, images, indices["train"], indices["val"]))
    if ocr_models is not None:
        trials.extend(ocr_trials(samples, images, indices["train"], indices["val"], ocr_models, ocr_gpu))
    summary, train_predictions, val_predictions, model = min(trials, key=selection_key)
    predictions = train_predictions + val_predictions
    by_page = {p.page_id: p for p in predictions}
    assert len(by_page) == len(samples)
    by_document = defaultdict(list)
    for prediction in predictions:
        by_document[prediction.source_document_id].append(prediction)
    grouper = WaybillGrouper()
    groups = [group for document, pages in sorted(by_document.items())
              for group in grouper.group(document, sorted(pages, key=lambda p: p.page_index))]
    if Counter(page_id for group in groups for page_id in group.page_ids) != Counter(by_page.keys()):
        raise RuntimeError("Grouping did not preserve all development pages")
    report = {
        "development_pages": {part: len(batch) for part, batch in indices.items()},
        "train_pdf_groups": len({samples[i]["group"] for i in indices["train"]}),
        "selected": summary, "trials": [trial[0] for trial in trials],
        "ocr_executed": ocr_models is not None,
        "grouping": {"groups": len(groups), "documents": len(by_document),
                     "statuses": dict(Counter(group.grouping_status for group in groups)),
                     "pages": len(predictions), "has_reference_groups": False},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".page-eval-", dir=output.parent) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        write_json(staged / "metrics.json", report)
        if model is not None:
            model.save(str(staged / "page-svm.xml"))
        write_json(staged / "classifications.json", [
            {"split": row["split"], "reference_type": row["page_type"], **asdict(by_page[row["sample_id"]])}
            for row in samples])
        write_json(staged / "groups.json", [asdict(group) for group in groups])
        image_paths = {row["sample_id"]: os.path.relpath(row["path"], output) for row in samples}
        write_report(staged / "index.html", report, samples, by_page, groups, image_paths)
        staged.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate page classification on train/validation only")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ocr-models", type=Path)
    parser.add_argument("--ocr-gpu", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.dataset, args.output, args.ocr_models, args.ocr_gpu)
    print(json.dumps({key: value for key, value in report.items() if key != "trials"}, indent=2))


if __name__ == "__main__":
    main()
