import argparse
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import unicodedata

import cv2
import numpy as np
import torch

from app.ml.field_cropper import FieldCropper
from app.ml.field_detector import Detection, FieldDetector
from app.ml.page_classifier import PagePrediction
from training.dataset.format import read_json, read_rows, sha256, write_json, write_rows
from training.scripts.detector_data import CLASS_NAMES, audit_dataset
from training.scripts.ocr_metrics import aggregate, score
from training.scripts.report_detector import compare, intersection_over_union
from training.scripts.review_detector_integration import PADDINGS


SPLITS = ("train", "val")
PREPROCESSING = ("P0", "P1", "P2", "P3", "P4", "P0-up", "P0-border")
DIGITS = "0123456789"
NUMERIC_CLASSES = {
    "odometer_start", "odometer_end", "distance_km", "departure_time", "return_time", "doc_date", "working_hours"
}
BASE_ALPHABETS = {name: DIGITS + " .,:/-+–—" for name in NUMERIC_CLASSES}
BASE_ALPHABETS["vehicle_plate"] = DIGITS + " АВЕКМНОРСТУХABEKMHOPCTYXавекмнорстухabekmhopctyx-"
WEIGHTS = ("craft_mlt_25k.pth", "cyrillic_g2.pth")


def image_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError("Invalid source image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image):
        raise OSError("Could not save crop")


def exact_crop(original, bbox):
    x0, y0, x1, y1 = bbox
    h, w = original.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Invalid reference bbox")
    box = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    left, top, right, bottom = box
    return original[top:bottom, left:right].copy(), box


def reference_crops(dataset, output, pages):
    samples = []
    for page in pages:
        split = page["split"]
        if split not in SPLITS:
            raise ValueError("Only Train and Validation are allowed")
        image_path = Path(page["image"])
        if (image_path.parts[:2] != ("images", split) or len(image_path.parts) != 3
                or not (dataset / image_path).resolve().is_relative_to((dataset / "images" / split).resolve())):
            raise ValueError("Unexpected image path")
        original = image_rgb(dataset / image_path)
        for field in page["fields"]:
            crop, actual = exact_crop(original, field["bbox_xyxy"])
            sample_id = f"r{len(samples):04d}"
            path = f"reference/{split}/{sample_id}.png"
            save_image(output / path, crop)
            samples.append({**field, "sample_id": sample_id, "page_id": page["sample_id"],
                            "source_document_id": page["document"], "split": split, "dpi": 300,
                            "crop_bbox_xyxy": actual, "crop_path": path, "sha256": sha256(output / path)})
    write_rows(output / "reference.jsonl", samples)
    return samples


def preprocess(rgb, method):
    if method == "P0":
        return rgb
    if method == "P0-up":
        h, w = rgb.shape[:2]
        factor = max(1.0, min(3.0, 96/h, max(1.0, 1600/w)))
        return cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    if method == "P0-border":
        border = max(4, round(rgb.shape[0] * 0.1))
        return cv2.copyMakeBorder(rgb, border, border, border, border, cv2.BORDER_CONSTANT,
                                  value=(255, 255, 255))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if method == "P1":
        return gray
    if method == "P2":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if method == "P3":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    if method == "P4":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)
    raise ValueError("Unknown preprocessing method")


def alphabets(samples, supported, configured):
    if not isinstance(configured, dict) or any(
        name not in CLASS_NAMES or not isinstance(base, str) or not base for name, base in configured.items()
    ):
        raise ValueError("Expected a mapping from canonical classes to nonempty alphabets")
    chars = {name: set(base) for name, base in configured.items()}
    for row in samples:
        if row["split"] == "train" and row["class_name"] in chars:
            chars[row["class_name"]].update(row["transcription"] or "")
    return {name: "".join(sorted(values & set(supported))) for name, values in sorted(chars.items())}


class EasyOCRExperiment:
    def __init__(self, models):
        import easyocr
        from easyocr.utils import calculate_md5

        checks = (easyocr.config.detection_models["craft"], easyocr.config.recognition_models["gen2"]["cyrillic_g2"])
        for item in checks:
            path = models / item["filename"]
            if not path.is_file():
                raise FileNotFoundError("Required offline EasyOCR weights are missing")
            if calculate_md5(path) != item["md5sum"]:
                raise ValueError("EasyOCR weights differ from published package checksums")
        self.reader = easyocr.Reader(["ru", "en"], gpu=True, model_storage_directory=str(models),
                                     download_enabled=False, verbose=False)

    def recognize(self, image, mode, allowlist=None):
        started = perf_counter()
        if (not isinstance(image, np.ndarray) or not image.size or image.dtype != np.uint8
                or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3))):
            return self.result([], started, "invalid_image")
        if np.ptp(image) == 0:
            return self.result([], started, "empty")
        try:
            if mode == "readtext":
                bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
                values = self.reader.readtext(bgr, allowlist=allowlist)
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
                values = self.reader.recognize(gray, allowlist=allowlist, reformat=False)
            values = sorted(values, key=lambda row: (min(p[1] for p in row[0]), min(p[0] for p in row[0])))
            return self.result(values, started)
        except Exception:
            return self.result([], started, "error")

    @staticmethod
    def result(values, started, status=None):
        text = " ".join(row[1] for row in values)
        return {"text": text, "confidence": float(values[0][2]) if len(values) == 1 else None,
                "segments": [{"text": v[1], "score": float(v[2])} for v in values],
                "score_type": "easyocr_uncalibrated_segment_score", "status": status or ("ok" if text else "empty"),
                "time_ms": (perf_counter() - started) * 1000}


def prediction(result, reference):
    return {**result, "reference": reference, "score": score(reference, result["text"])}


def summary(rows):
    def metrics(pairs):
        results = [r for _, r in pairs]
        times = [r["time_ms"] for r in results if r["time_ms"] is not None]
        return {**aggregate(results), "timed_examples": len(times), "median_ms": median(times) if times else None}

    return {**metrics(rows), "by_class": {name: metrics([(s, r) for s, r in rows if s["class_name"] == name])
                                         for name in CLASS_NAMES},
            "by_text_type": {kind: metrics([(s, r) for s, r in rows if s["text_type"] == kind])
                             for kind in ("handwritten", "mixed", "printed", "not_applicable")}}


def reference_trials(output, samples, engine, configured):
    allowed = alphabets(samples, engine.reader.character, configured)
    variants = defaultdict(dict)
    for sample in samples:
        original = image_rgb(output / sample["crop_path"])
        for method in PREPROCESSING:
            image = preprocess(original, method)
            if method != "P0":
                save_image(output / "preprocessed" / method / (sample["sample_id"] + ".png"), image)
            for mode in ("readtext", "recognize"):
                for constraint in ("free", "allowlist"):
                    allow = allowed.get(sample["class_name"]) if constraint == "allowlist" else None
                    result = engine.recognize(image, mode, allow) if allow or constraint == "free" else (
                        variants[f"{mode}/{method}/free"][sample["sample_id"]])
                    variants[f"{mode}/{method}/{constraint}"][sample["sample_id"]] = prediction(
                        result, sample["transcription"])
    summaries = {key: {split: summary([(s, rows[s["sample_id"]]) for s in samples if s["split"] == split])
                       for split in SPLITS} for key, rows in variants.items()}
    winner = min(summaries, key=lambda k: (summaries[k]["train"]["cer"], -summaries[k]["train"]["exact_match"],
                                          -summaries[k]["train"]["empty_accuracy"], k))
    return summaries, variants, winner, allowed


def ocr_diagnostics(samples, results):
    groups = {"digits": lambda s: any(c.isdigit() for c in (s["transcription"] or "")),
              "cyrillic": lambda s: any("CYRILLIC" in unicodedata.name(c, "") for c in (s["transcription"] or "")),
              "plates": lambda s: s["class_name"] == "vehicle_plate",
              "names": lambda s: s["class_name"] == "driver_name"}
    return {split: {key: aggregate([results[s["sample_id"]] for s in samples if s["split"] == split and select(s)])
                    for key, select in groups.items()} for split in SPLITS}


def detected_trials(dataset, output, pages, samples, models, engine, winner, allowed):
    from training.scripts.compare_detector_runs import intersect, size

    mode, method, constraint = winner.split("/")
    detector = FieldDetector(models)
    if detector.status != "ready":
        raise RuntimeError("Approved detection model is not ready")
    fields = defaultdict(list)
    for sample in samples:
        fields[sample["page_id"]].append(sample)
    results = {}
    for padding in PADDINGS:
        key = f"{padding[0]:g},{padding[1]:g}"
        cropper = FieldCropper(*padding)
        rows = []
        for n, page in enumerate(pages):
            original = image_rgb(dataset / page["image"])
            truth = fields[page["sample_id"]]
            if padding == PADDINGS[0]:
                ref = PagePrediction(page["document"], page["sample_id"], n+1, page["page_type"],
                                     "reference_for_evaluation", "waybill-v1")
                found = detector.detect(original, ref)
                if found.status != "ready":
                    raise RuntimeError("Field detection did not complete")
                page["ocr_experiment_detections"] = [asdict(d) for d in found.detections]
            guesses = page["ocr_experiment_detections"]
            by_id = {}
            for j, guess in enumerate(guesses):
                crop, info = cropper.crop(original, Detection(**guess))
                path = f"predicted/{key}/p{n:02d}-{j:03d}.png"
                save_image(output / path, crop)
                allow = allowed.get(guess["class_name"]) if constraint == "allowlist" else None
                raw = engine.recognize(preprocess(crop, method), mode, allow)
                by_id[guess["detection_id"]] = {**guess, **asdict(info), "crop_path": path,
                                                "recognition": raw, "split": page["split"]}
            comparisons = {}
            for group in ("primary", "all"):
                available = [r for r in guesses if group == "all" or r["confidence_group"] == "primary"]
                matched, misses = compare(truth, available)
                comparisons[group] = {"pairs": [], "misses": [truth[i]["sample_id"] for i in misses]}
                for match in matched:
                    d = by_id[match["detection_id"]]
                    idx = match["matched_field"]
                    pair = {"detection_id": match["detection_id"], "iou": match["iou"],
                            "sample_id": None if idx is None else truth[idx]["sample_id"]}
                    if idx is not None:
                        target = truth[idx]["bbox_xyxy"]
                        box = d["crop_bbox_xyxy"]
                        pair.update(coverage=size(intersect(target, box)) / size(target),
                                    neighboring_fields_added=sum(
                                        size(intersect(box, other["bbox_xyxy"])) -
                                        size(intersect(d["bbox_xyxy"], other["bbox_xyxy"])) >= 0.05 * size(other["bbox_xyxy"])
                                        for i, other in enumerate(truth) if i != idx))
                    comparisons[group]["pairs"].append(pair)
            rows.append({"split": page["split"], "detections": by_id, "comparisons": comparisons})
        results[key] = rows
    return results


def detected_summary(samples, raw):
    by_id = {s["sample_id"]: s for s in samples}
    by_page = defaultdict(list)
    for sample in samples:
        by_page[sample["page_id"]].append(sample)
    out = {}
    for padding, pages in raw.items():
        out[padding] = {}
        for split in SPLITS:
            out[padding][split] = {}
            candidate_pairs = []
            candidate_unmatched = candidate_unmatched_with_text = 0
            for page in (p for p in pages if p["split"] == split):
                for det in page["detections"].values():
                    if det["confidence_group"] != "candidate":
                        continue
                    iou, sample_id = max(
                        ((intersection_over_union(det["bbox_xyxy"], s["bbox_xyxy"]), s["sample_id"])
                         for s in by_page[det["page_id"]] if s["class_id"] == det["class_id"]),
                        default=(0, None))
                    if iou < 0.5:
                        candidate_unmatched += 1
                        candidate_unmatched_with_text += bool(det["recognition"]["text"])
                        continue
                    sample = by_id[sample_id]
                    candidate_pairs.append((sample, prediction(det["recognition"], sample["transcription"])))
            out[padding][split]["candidates_independent"] = {
                "matched": summary(candidate_pairs), "unmatched_detections": candidate_unmatched,
                "unmatched_with_text": candidate_unmatched_with_text}
            for group in ("primary", "all"):
                paired, missing = [], []
                unmatched = unmatched_nonempty = cropped = neighbor = candidate_boxes = 0
                for page in (p for p in pages if p["split"] == split):
                    comparison = page["comparisons"][group]
                    for pair in comparison["pairs"]:
                        det = page["detections"][pair["detection_id"]]
                        candidate_boxes += det["confidence_group"] == "candidate"
                        if pair["sample_id"] is None:
                            unmatched += 1
                            unmatched_nonempty += bool(det["recognition"]["text"])
                            continue
                        sample = by_id[pair["sample_id"]]
                        paired.append((sample, prediction(det["recognition"], sample["transcription"])))
                        cropped += pair["coverage"] < 0.95
                        neighbor += pair["neighboring_fields_added"]
                    for id_ in comparison["misses"]:
                        sample = by_id[id_]
                        missing.append((sample, prediction({"text": "", "status": "missing", "time_ms": None},
                                                           sample["transcription"])))
                out[padding][split][group] = {"matched": summary(paired), "end_to_end": summary(paired+missing),
                                              "unmatched_detections": unmatched, "candidate_boxes": candidate_boxes,
                                              "unmatched_with_text": unmatched_nonempty, "coverage_under_95": cropped,
                                              "neighboring_fields_added": neighbor}
    return out


def run(dataset, output, easyocr_dir, detector_dir, configured=None):
    pages, audit = audit_dataset(dataset, inspect_test=False)
    pages = [p for p in pages if p["split"] in SPLITS]
    output.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    started = perf_counter()
    engine = EasyOCRExperiment(easyocr_dir)
    samples = reference_crops(dataset.resolve(), output, pages)
    if configured is None:
        configured = BASE_ALPHABETS
    stats, predictions, winner, allowed = reference_trials(output, samples, engine, configured)
    easyocr_vram = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    detections = detected_trials(dataset, output, pages, samples, detector_dir, engine, winner, allowed)
    by_detector = detected_summary(samples, detections)
    meta = {"dataset": {**audit, "splits": {s: audit["splits"][s] for s in SPLITS}}, "selection": winner,
            "sample_count": len(samples), "test_used": False, "languages": ["ru", "en"],
            "versions": {p: version(p) for p in ("easyocr", "torch", "opencv-python-headless")},
            "weights_sha256": {p: sha256(easyocr_dir / p) for p in WEIGHTS},
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(), "initial_free_bytes": free,
            "total_gpu_bytes": total, "easyocr_peak_reserved_bytes": easyocr_vram,
            "detector_and_ocr_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "runtime_seconds": perf_counter()-started, "allowlist_classes": sorted(allowed),
            "allowlist_config": configured, "effective_allowlists": allowed,
            "tr_ocr": {"status": "license_unconfirmed", "revision": "5342fbb29ec56eb677f553738c2fcc2befd6b0ab"}}
    write_json(output / "metadata.json", meta)
    write_json(output / "predictions.json", predictions)
    write_json(output / "detected.json", detections)
    results = {"reference": stats, "detected": by_detector, "diagnostics": ocr_diagnostics(samples, predictions[winner])}
    write_json(output / "metrics.json", results)
    from training.scripts.ocr_baseline_report import create_report

    create_report(output, samples, predictions, detections, meta, results)
    print(f"OCR research finished: {len(samples)} reference crops; selected {winner}")


def rebuild_report(output):
    """Recreate derived summaries and HTML from a finished experiment."""
    from training.scripts.ocr_baseline_report import create_report

    samples = read_rows(output / "reference.jsonl")
    if {s["split"] for s in samples} != set(SPLITS):
        raise ValueError("Expected only Train and Validation")
    predictions = read_json(output / "predictions.json")
    detections = read_json(output / "detected.json")
    meta = read_json(output / "metadata.json")
    if "allowlist_config" not in meta:
        from easyocr.config import recognition_models

        supported = recognition_models["gen2"]["cyrillic_g2"]["characters"]
        meta["allowlist_config"] = BASE_ALPHABETS
        meta["effective_allowlists"] = alphabets(samples, supported, BASE_ALPHABETS)
        write_json(output / "metadata.json", meta)
    metrics = read_json(output / "metrics.json")
    metrics["detected"] = detected_summary(samples, detections)
    write_json(output / "metrics.json", metrics)
    create_report(output, samples, predictions, detections, meta, metrics)


def main():
    parser = argparse.ArgumentParser(description="Offline OCR baseline on Train and Validation")
    for name in ("dataset", "output", "easyocr-dir", "detector-dir"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--allowlist-config", type=Path, help="Optional JSON mapping of class names to character sets")
    parser.add_argument("--rebuild-report", action="store_true", help="Regenerate report from saved predictions")
    args = parser.parse_args()
    if args.rebuild_report and args.output:
        rebuild_report(args.output)
        return
    if not all((args.dataset, args.output, args.easyocr_dir, args.detector_dir)):
        parser.error("Provide --output for report rebuild, or all four paths to run recognition")
    config = read_json(args.allowlist_config) if args.allowlist_config else None
    run(args.dataset, args.output, args.easyocr_dir, args.detector_dir, config)


if __name__ == "__main__":
    main()
