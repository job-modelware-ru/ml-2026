import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from app.ml.htr import HTR, prepare
from training.dataset.format import read_json, read_rows, sha256, write_json
from training.scripts.ocr_baseline import SPLITS, detected_summary, image_rgb, prediction, save_image, summary


MODEL = "Kansallisarkisto/cyrillic-large-handwritten"
REVISION = "e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f"
WEIGHT_SHA256 = "b90967859aaad80491df4001209adf9a269ca1744a9134c20f3e0182e453da67"
MODEL_FILES = ("config.json", "generation_config.json", "processor_config.json",
               "tokenizer.json", "tokenizer_config.json", "model.safetensors")
MODES = ("H0", "H1", "H2", "H3")
BASELINE = "recognize/P0/allowlist"


def verify_bundle(directory):
    manifest = read_json(directory / "checksums.json")
    if (manifest["repo"], manifest["revision"]) != (MODEL, REVISION) or set(manifest["files"]) != set(MODEL_FILES):
        raise ValueError("Unexpected HTR revision or inventory")
    for name in MODEL_FILES:
        path = directory / name
        info = manifest["files"][name]
        if path.stat().st_size != info["size"] or sha256(path) != info["sha256"]:
            raise ValueError("Invalid HTR artifact checksum")
    if manifest["files"]["model.safetensors"]["sha256"] != WEIGHT_SHA256:
        raise ValueError("HTR weights differ from published digest")
    config = read_json(directory / "config.json")
    if (config["model_type"], config["encoder"]["model_type"], config["decoder"]["model_type"]) != (
        "vision-encoder-decoder", "dinov2", "roberta"
    ):
        raise ValueError("Unexpected HTR model architecture")
    return manifest


def checked_crop(baseline, split, relative, kind):
    if split not in SPLITS:
        raise ValueError("Only Train and Validation are allowed")
    path = Path(relative)
    if path.parts[0:1] != (kind,) or "test" in path.parts or ".." in path.parts:
        raise ValueError("Invalid local crop path")
    if kind == "reference" and path.parts[:2] != ("reference", split):
        raise ValueError("Unexpected reference split")
    full = (baseline / path).resolve()
    if not full.is_relative_to(baseline.resolve()):
        raise ValueError("Invalid crop location")
    return full


def load_references(baseline):
    rows = read_rows(baseline / "reference.jsonl")
    counts = Counter((s["split"], bool(s["transcription"])) for s in rows)
    if counts != {("train", True): 138, ("train", False): 12, ("val", True): 7, ("val", False): 3}:
        raise ValueError("Unexpected HTR reference partitions")
    for row in rows:
        file = checked_crop(baseline, row["split"], row["crop_path"], "reference")
        if sha256(file) != row["sha256"]:
            raise ValueError("Reference crop differs from EasyOCR study")
    return rows


def pilot_ids(samples):
    train = [r for r in samples if r["split"] == "train"]
    classes = ("doc_date", "departure_time", "odometer_start", "vehicle_plate", "vehicle_model", "driver_name")
    return [next(s for s in train if s["class_name"] == name and s["state"] == "filled") for name in classes] + [
        next(s for s in train if s["state"] == "empty")]


def pilot(baseline, samples, engine):
    subset = pilot_ids(samples)
    output = {}
    torch.cuda.init()
    for label, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            engine.move("cuda:0", dtype)
            rows = [(s, prediction(engine.recognize(image_rgb(baseline / s["crop_path"]), "H0", check_scores=True),
                                   s["transcription"]))
                    for s in subset]
            stability = all(r["status"] in {"empty", "ok"} for _, r in rows)
            output[label] = {"ok": stability, "results": {s["sample_id"]: r for s, r in rows},
                             "metrics": summary(rows), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        except torch.cuda.OutOfMemoryError:
            output[label] = {"ok": False, "status": "cuda_oom"}
        finally:
            engine.move("cpu", dtype)
    for label, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        if output[label]["ok"]:
            if label == "fp32":
                # Restore the original values after testing the FP16 conversion.
                engine.model = HTR(engine.directory).model
            engine.move("cuda:0", dtype)
            return output, label
    raise RuntimeError("Both CUDA precisions failed the HTR pilot")


def main():
    parser = argparse.ArgumentParser(description="Offline HTR evaluation")
    for name in ("baseline", "bundle", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    run(args.baseline, args.bundle, args.output, args.pilot_only)


def run(baseline, bundle, output, pilot_only=False):
    started = perf_counter()
    manifest = verify_bundle(bundle)
    samples = load_references(baseline)
    output.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    engine = HTR(bundle)
    pilot_metrics, precision = pilot(baseline, samples, engine)
    write_json(output / "pilot.json", pilot_metrics)
    print(f"HTR pilot passed; selected {precision}", flush=True)
    if pilot_only:
        return
    torch.cuda.reset_peak_memory_stats()
    easy_metrics = read_json(baseline / "metrics.json")
    easy_raw = read_json(baseline / "predictions.json")[BASELINE]
    metrics, raw, selected = reference_trials(baseline, output, samples, engine)
    detected = replay_detector(baseline, engine, *selected)
    by_detector = detected_summary(samples, detected)
    meta = {"manifest": manifest, "precision": precision, "test_used": False, "batch_size": 1,
            "generation": {**engine.generation, "num_beams": selected[1]}, "preprocessing": selected[0],
            "detector_replay": {"model": "waybill-detector-v1", "candidate_confidence": 0.01,
                                "primary_confidence": 0.15, "nms_iou": 0.70, "imgsz": 1280,
                                "baseline_detections_sha256": sha256(baseline / "detected.json")},
            "reference_sha256": sha256(baseline / "reference.jsonl"), "attention": "sdpa",
            "versions": {p: version(p) for p in ("transformers", "tokenizers", "safetensors", "torch")},
            "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "runtime_seconds": perf_counter()-started}
    write_json(output / "metadata.json", meta)
    write_json(output / "predictions.json", raw)
    write_json(output / "detected.json", detected)
    comparisons = {split: delta(metrics[trial_key(*selected)][split], easy_metrics["reference"][BASELINE][split])
                   for split in SPLITS}
    results = {"reference": metrics, "detected": by_detector, "comparison_with_easyocr": comparisons}
    write_json(output / "metrics.json", results)
    from training.scripts.htr_research_report import report

    report(output, baseline, samples, raw, easy_raw, results, meta, pilot_metrics)
    print("HTR benchmark completed", flush=True)


def trial_key(method, beams):
    return f"{method}/beams{beams}"


def reference_trials(baseline, output, samples, engine):
    stats, predictions = {}, {}

    def trial(method, beams, split):
        key = trial_key(method, beams)
        rows = []
        for sample in samples:
            if sample["split"] != split:
                continue
            rgb = image_rgb(baseline / sample["crop_path"])
            if split == "train" and beams == 1 and method != "H0":
                save_image(output / "preprocessed" / method / (sample["sample_id"] + ".png"),
                           np.array(prepare(rgb, method)))
            row = prediction(engine.recognize(rgb, method, beams), sample["transcription"])
            rows.append((sample, row))
        if any(r["status"] not in {"ok", "empty"} for _, r in rows):
            raise RuntimeError("HTR recognition failed during a reference trial")
        predictions.setdefault(key, {}).update((s["sample_id"], r) for s, r in rows)
        stats.setdefault(key, {})[split] = summary(rows)
        print(f"HTR reference trial {split} {key} complete", flush=True)

    for method in MODES:
        trial(method, 1, "train")
    rank = lambda key: (stats[key]["train"]["cer"], -stats[key]["train"]["exact_match"], key)
    best = min(stats, key=rank).split("/")[0]
    trial(best, 3, "train")
    selected = min(stats, key=rank)
    beams = int(selected.rsplit("beams", 1)[1])
    trial(best, beams, "val")
    for sample in samples:
        if sample["split"] == "val" and best != "H0":
            path = baseline / sample["crop_path"]
            save_image(output / "preprocessed" / best / (sample["sample_id"] + ".png"),
                       np.array(prepare(image_rgb(path), best)))
    return stats, predictions, (best, beams)


def replay_detector(baseline, engine, method, beams):
    stored = read_json(baseline / "detected.json")
    validate_detector_replay(stored)
    for padding, pages in stored.items():
        for page in pages:
            for d in page["detections"].values():
                path = checked_crop(baseline, page["split"], d["crop_path"], "predicted")
                d["recognition"] = engine.recognize(image_rgb(path), method, beams)
                if d["recognition"]["status"] not in {"ok", "empty"}:
                    raise RuntimeError("HTR recognition failed during detector replay")
        print(f"HTR on YOLO crops at {padding} complete", flush=True)
    return stored


def validate_detector_replay(stored):
    if set(stored) != {"0,0", "0.04,0.08", "0.08,0.15"}:
        raise ValueError("Unexpected detector padding study")
    for pages in stored.values():
        if Counter(p["split"] for p in pages) != {"train": 30, "val": 2}:
            raise ValueError("Expected only Train and Validation detector pages")
        for page in pages:
            for detection in page["detections"].values():
                confidence = detection["confidence"]
                expected_group = "primary" if confidence >= 0.15 else "candidate"
                if (detection["model_version"] != "waybill-detector-v1" or not 0.01 <= confidence <= 1
                        or detection["confidence_group"] != expected_group or detection["split"] != page["split"]):
                    raise ValueError("Unexpected detector configuration")


def delta(htr, baseline):
    return {"cer_points": (htr["cer"]-baseline["cer"])*100,
            "cer_relative_percent": (htr["cer"]/baseline["cer"]-1)*100,
            "exact_match_points": (htr["exact_match"]-baseline["exact_match"])*100,
            "empty_accuracy_points": (htr["empty_accuracy"]-baseline["empty_accuracy"])*100,
            "median_ms_delta": htr["median_ms"]-baseline["median_ms"]}


if __name__ == "__main__":
    main()
