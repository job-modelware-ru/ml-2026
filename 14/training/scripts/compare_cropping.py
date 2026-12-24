import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import tempfile
from time import perf_counter
from urllib.parse import quote

import cv2
import yaml

from app.ml.crop_experiment import ExperimentConfig, METHODS, compare_crop, crop_rgb
from app.ml.dataset import file_sha256


def _write_crop(path, rgb):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    path.write_bytes(encoded.tobytes())


def _summary(pages):
    output = {}
    for method in METHODS:
        results = [page["results"][method] for page in pages]
        fractions = [result["area_fraction"] for result in results]
        cropped = sum(result["status"] == "applied" for result in results)
        output[method] = {
            "cropped": cropped,
            "fallback": len(results) - cropped,
            "area_mean": mean(fractions),
            "area_median": median(fractions),
            "area_min": min(fractions),
            "area_max": max(fractions),
            "seconds": sum(result["seconds"] for result in results),
            "image_sizes_px": dict(Counter(
                f'{result["width"]}x{result["height"]}' for result in results
            )),
            "statuses": dict(Counter(result["status"] for result in results)),
        }
    return output


def _compare_page(row, index, input_root, staged, original_prefix, config):
    original_relative = row["original_image_path"]
    source = (input_root / original_relative).resolve()
    if not source.is_relative_to(input_root) or file_sha256(source) != row["original_image_sha256"]:
        raise ValueError(f"Original PNG path or SHA-256 mismatch at row {index}")
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (row["height"], row["width"], 3):
        raise ValueError(f"Original PNG could not be decoded at row {index}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    del bgr
    original_url = original_prefix.rstrip("/") + "/" + quote(original_relative)
    page = {
        "document_id": row["source_document_id"],
        "page_number": row["page_number"],
        "width": row["width"],
        "height": row["height"],
        "original_url": original_url,
        "results": {},
    }
    cache = {}
    for method in METHODS:
        start = perf_counter()
        result = compare_crop(rgb, method, config)
        duration = perf_counter() - start
        left, top, right, bottom = result.bbox
        artifact = original_url
        if result.status == "applied":
            if result.bbox not in cache:
                cache[result.bbox] = f"images/{index:03d}-{method}.png"
                _write_crop(staged / cache[result.bbox], crop_rgb(rgb, result.bbox))
            artifact = cache[result.bbox]
        page["results"][method] = {
            "bbox": result.bbox,
            "status": result.status,
            "area_fraction": result.area_fraction,
            "width": right - left,
            "height": bottom - top,
            "seconds": duration,
            "warnings": result.warnings,
            "diagnostics": result.diagnostics,
            "from_original": result.from_original.tolist(),
            "to_original": result.to_original.tolist(),
            "image_url": artifact,
        }
    return page


def run_comparison(input_root, output, config, original_prefix, template_path):
    input_root, output = input_root.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(input_root):
        raise ValueError("Experiment output must be new and outside the processed dataset")
    start = perf_counter()
    manifest_path = input_root / "manifest.jsonl"
    manifest = manifest_path.read_bytes()
    fingerprint = hashlib.sha256(manifest).hexdigest()
    report_snapshot = (input_root / "processing_report.json").read_bytes()
    if json.loads(report_snapshot)["manifest_sha256"] != fingerprint:
        raise ValueError("Processing report does not match the manifest")
    rows = [json.loads(line) for line in manifest.splitlines()]
    if not rows:
        raise ValueError("There are no pages to compare")
    template = template_path.read_text(encoding="utf-8")
    if template.count("__REPORT_DATA__") != 1:
        raise ValueError("Invalid local report template")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".cropping-") as directory:
        staged = Path(directory)
        (staged / "images").mkdir()
        pages = []
        for index, row in enumerate(rows, 1):
            pages.append(_compare_page(row, index, input_root, staged, original_prefix, config))
            print(f"Compared {index}/{len(rows)} pages", flush=True)
        if (file_sha256(manifest_path) != fingerprint
                or (input_root / "processing_report.json").read_bytes() != report_snapshot):
            raise ValueError("Processed dataset changed during the experiment")
        result = {
            "manifest_sha256": fingerprint,
            "page_count": len(pages),
            "document_count": len({page["document_id"] for page in pages}),
            "config": asdict(config),
            "methods": METHODS,
            "summary": _summary(pages),
            "pages": pages,
            "wall_seconds": perf_counter() - start,
        }
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
        (staged / "results.json").write_text(payload, encoding="utf-8")
        (staged / "index.html").write_text(
            template.replace("__REPORT_DATA__", payload.replace("<", "\\u003c")), encoding="utf-8"
        )
        staged.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description="Compare experimental crop variants on a processed dataset")
    parser.add_argument("--input", type=Path, default=Path("/input"))
    parser.add_argument("--output", type=Path, default=Path("/experiment/cropping"))
    parser.add_argument("--config", type=Path, default=Path("training/configs/cropping-experiment.yaml"))
    parser.add_argument("--original-prefix", default="../../processed")
    args = parser.parse_args()
    config = ExperimentConfig(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    result = run_comparison(
        args.input, args.output, config, args.original_prefix,
        Path(__file__).with_name("cropping_report_template.html"),
    )
    print(json.dumps({key: result[key] for key in ("page_count", "document_count", "summary", "wall_seconds")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
