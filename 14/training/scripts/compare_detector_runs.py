import argparse
from collections import Counter
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import numpy as np
import yaml

from training.dataset.format import read_json, sha256, write_json
from training.scripts.detector_data import CLASS_NAMES, audit_dataset, trainval_config
from training.scripts.report_detector import compare, intersection_over_union
from training.scripts.training_review import write_review
from training.scripts.train_detector import local_plot_fonts, offline_ultralytics


THRESHOLDS = (0.25, 0.1, 0.05, 0.01, 0.001)
RUN_NAMES = {"e1": "e1-baseline-v1", "e2": "e2-augmentation-v1"}


def fraction(num, denom):
    return num / denom if denom else 0.0


def size(box):
    return max(0, box[2]-box[0]) * max(0, box[3]-box[1])


def intersect(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def appearance(image, bbox, selected):
    x0, y0, x1, y1 = [int(value) for value in (np.floor(bbox[0]), np.floor(bbox[1]),
                                             np.ceil(bbox[2]), np.ceil(bbox[3]))]
    crop = image[y0:y1, x0:x1]
    if not crop.size or int(crop.max()) - int(crop.min()) < 15:
        return None
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ys, xs = np.nonzero(ink)
    if len(xs) < 10:
        return None
    xs, ys = xs + x0 + 0.5, ys + y0 + 0.5
    included = (xs >= selected[0]) & (xs < selected[2]) & (ys >= selected[1]) & (ys < selected[3])
    return float(included.mean())


def localization(fields, prediction, image):
    index = prediction["matched_field"]
    target, detected = fields[index]["bbox_xyxy"], prediction["bbox_xyxy"]
    overlap = size(intersect(target, detected))
    neighbors = []
    for i, other in enumerate(fields):
        if i == index:
            continue
        covered = fraction(size(intersect(detected, other["bbox_xyxy"])), size(other["bbox_xyxy"]))
        original_overlap = fraction(size(intersect(target, other["bbox_xyxy"])), size(other["bbox_xyxy"]))
        if covered - original_overlap >= 0.05:
            neighbors.append({"class": other["class_name"], "extra_coverage": covered-original_overlap})
    return {"reference_coverage": fraction(overlap, size(target)),
            "area_ratio": fraction(size(detected), size(target)),
            "extra_area_fraction": 1.0-fraction(overlap, size(detected)),
            "possible_text_clipping": fraction(overlap, size(target)) < 0.95,
            "ink_coverage_proxy": appearance(image, target, detected) if fields[index]["filled"] else None,
            "neighbor_spill": neighbors}


def aggregate(pages, threshold):
    hits = false = missed = 0
    ious = []
    missing_classes = Counter()
    for page in pages:
        relevant = [p for p in page["predictions"] if p["confidence"] >= threshold]
        matched, misses = compare(page["fields"], relevant)
        ious.extend(p["iou"] for p in matched if p["status"] == "matched")
        false += sum(p["status"] == "false_positive" for p in matched)
        hits += len(relevant) - sum(p["status"] == "false_positive" for p in matched)
        missed += len(misses)
        missing_classes.update(page["fields"][i]["class_name"] for i in misses)
    precision = fraction(hits, hits+false)
    recall = fraction(hits, hits+missed)
    return {"tp": hits, "fp": false, "fn": missed, "precision": precision, "recall": recall,
            "f1": fraction(2*precision*recall, precision+recall), "matched_ious": ious,
            "missing_classes": dict(missing_classes)}


def inference(detector, dataset, val, imgsz):
    import torch

    def predict(path):
        return detector.predict(source=str(path), imgsz=imgsz, device=0, conf=0.001,
                                iou=0.7, max_det=300, half=False, verbose=False)[0]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pages, times = [], []
    for row in val:
        path = dataset / row["image"]
        pick = predict(path)
        original = pick.boxes.data.detach().cpu().numpy()
        for _ in range(3):
            torch.cuda.synchronize()
            start = perf_counter()
            other = predict(path)
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
            np.testing.assert_allclose(other.boxes.data.detach().cpu().numpy(), original, rtol=0, atol=1e-5)
        fields = [{key: field[key] for key in ("class_id", "class_name", "bbox_xyxy")} |
                  {"filled": field["state"] == "filled"} for field in row["fields"]]
        predictions = [{"class_id": int(cls), "class_name": CLASS_NAMES[int(cls)],
                        "confidence": float(conf), "bbox_xyxy": [float(x) for x in box]}
                       for *box, conf, cls in original]
        matched, missed = compare(fields, [p for p in predictions if p["confidence"] >= THRESHOLDS[0]])
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        for p in matched:
            if p["status"] == "matched":
                p["localization"] = localization(fields, p, gray)
        nearest = []
        for field in fields:
            ranked = sorted(((intersection_over_union(p["bbox_xyxy"], field["bbox_xyxy"]), p)
                             for p in predictions), key=lambda x: x[0], reverse=True)
            best_any = ranked[0] if ranked else (0.0, None)
            best_same = next((p for p in ranked if p[1]["class_id"] == field["class_id"]), (0.0, None))
            nearest.append({"class": field["class_name"], "best_iou_any_class": best_any[0],
                            "best_iou_correct_class": best_same[0],
                            "candidate_class": best_any[1]["class_name"] if best_any[1] else None,
                            "candidate_confidence": best_any[1]["confidence"] if best_any[1] else None})
        pages.append({"image": row["image"], "page_type": row["page_type"], "width": row["width"],
                      "height": row["height"], "fields": fields, "predictions": predictions,
                      "primary_predictions": matched, "missed": missed, "nearest": nearest})
    return pages, {"mean_ms": mean(times), "median_ms": median(times), "samples": len(times),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "same_predictions_on_repeats": True, "atol": 1e-5}


def evaluate_one(dataset, root, name, val, audit, *, folder_name=None, artifact_dir=None):
    from ultralytics import YOLO

    folder = root / (folder_name or RUN_NAMES[name])
    artifacts = artifact_dir or folder
    artifacts.mkdir(parents=True, exist_ok=True)
    training = read_json(folder / "training.json")
    if training["status"] != "completed" or training["dataset"] != audit:
        raise ValueError("A completed run on the unchanged dataset is required")
    config = folder / "train-val.yaml"
    if yaml.safe_load(config.read_text(encoding="utf-8")) != trainval_config(dataset):
        raise ValueError("Inconsistent validation config")
    run = folder / "run"
    checkpoints = {}
    with local_plot_fonts():
        for label in ("last", "best"):
            path = run / f"weights/{label}.pt"
            detector = YOLO(str(path))
            if detector.task != "detect" or detector.names != dict(enumerate(CLASS_NAMES)):
                raise ValueError("Validation checkpoint class order mismatch")
            checkpoints[label] = {"sha256": sha256(path), "bytes": path.stat().st_size,
                                  "path": str(path.relative_to(root))}
        pages, speed = inference(detector, dataset, val, training["imgsz"])
        metrics = detector.val(data=str(config), split="val", imgsz=training["imgsz"], batch=1,
                               device=0, workers=0, plots=True, project=str(artifacts), name="validation",
                               verbose=False)
    support = Counter(f["class_name"] for p in pages for f in p["fields"])
    by_class = {c: {"support": support[c], "precision": None, "recall": None, "ap50": None,
                    "ap50_95": None} for c in CLASS_NAMES}
    for i, class_id in enumerate(metrics.box.ap_class_index):
        by_class[CLASS_NAMES[int(class_id)]].update(dict(zip(
            ("precision", "recall", "ap50", "ap50_95"), map(float, metrics.class_result(i)), strict=True)))
    with (run / "results.csv").open(newline="", encoding="utf-8-sig") as file:
        history = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    if (len(history) != training["epochs_completed"]
            or any(not isfinite(value) for row in history for value in row.values())):
        raise ValueError("Incomplete or non-finite training history")
    result = {"training": training, "checkpoints": checkpoints,
              "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
              "by_class": by_class, "history": history, "inference": speed, "pages": pages,
              "thresholds": {str(t): aggregate(pages, t) for t in THRESHOLDS}}
    write_json(artifacts / "validation-metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Compare both detector experiments on validation")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    offline_ultralytics()
    rows, audit = audit_dataset(args.dataset, inspect_test=False)
    val = [row for row in rows if row["split"] == "val"]
    results = {}
    for name in RUN_NAMES:
        results[name] = evaluate_one(args.dataset, args.output, name, val, audit)
    write_review(args.dataset, args.output, results)
    print(json.dumps({name: {key: item[key] for key in ("metrics", "thresholds", "inference")}
                      for name, item in results.items()}, indent=2))


if __name__ == "__main__":
    main()
