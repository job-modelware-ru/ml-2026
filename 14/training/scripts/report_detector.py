import argparse
from collections import Counter
import csv
from html import escape
from math import isfinite
from pathlib import Path

import yaml

from training.dataset.format import read_json, sha256, write_json
from training.scripts.detector_data import CLASS_NAMES, RESOLUTIONS, audit_dataset, trainval_config
from training.scripts.train_detector import local_plot_fonts, offline_ultralytics


def intersection_over_union(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


def compare(fields, predictions):
    unused = set(range(len(fields)))
    output = []
    for prediction in sorted(predictions, key=lambda row: -row["confidence"]):
        matching = [(intersection_over_union(prediction["bbox_xyxy"], fields[i]["bbox_xyxy"]), i)
                    for i in sorted(unused) if fields[i]["class_id"] == prediction["class_id"]]
        score, match = max(matching, default=(0.0, None))
        if score >= 0.5:
            unused.remove(match)
        else:
            match = None
        output.append({**prediction, "status": "matched" if match is not None else "false_positive",
                       "matched_field": match, "iou": score})
    return output, sorted(unused)


def report(dataset, experiment, run_folder):
    from ultralytics import YOLO

    offline_ultralytics()
    run = experiment / run_folder
    metrics_path = run / "training.json"
    training = read_json(metrics_path)
    if training["status"] != "completed":
        raise ValueError("A completed smoke run is required")
    rows, audit = audit_dataset(dataset)
    if audit != training["dataset"]:
        raise ValueError("Dataset changed after training")
    val = [row for row in rows if row["split"] == "val"]
    config = run / "train-val.yaml"
    if yaml.safe_load(config.read_text(encoding="utf-8")) != trainval_config(dataset):
        raise ValueError("Validation configuration differs from the protected train-val dataset")
    stats = read_json(run / "object-statistics.json")
    config_data = read_json(run / "effective-config.json")
    files = run / "run"
    eval_dir = experiment / "validation"
    eval_dir.mkdir(exist_ok=False)
    checkpoints = {}
    with local_plot_fonts():
        for label in ("best", "last"):
            path = files / "weights" / f"{label}.pt"
            detector = YOLO(str(path))
            if detector.task != "detect" or detector.names != dict(enumerate(CLASS_NAMES)):
                raise ValueError("Checkpoint does not encode the ten detector classes in order")
            checkpoints[label] = {"sha256": sha256(path), "bytes": path.stat().st_size}
            if label == "last":
                continue
            metrics = detector.val(data=str(config), split="val", imgsz=training["imgsz"], batch=1,
                                   device=0, plots=False, workers=0, project=str(eval_dir), name="best",
                                   verbose=False)
            checkpoints[label]["metrics"] = {key: float(value) for key, value in metrics.results_dict.items()}
            support = Counter(field["class_id"] for row in val for field in row["fields"])
            by_class = {name: {"support": support.get(i, 0), "precision": None, "recall": None,
                               "map50": None, "map50_95": None} for i, name in enumerate(CLASS_NAMES)}
            for idx, class_id in enumerate(metrics.box.ap_class_index):
                p, r, map50, map_all = metrics.class_result(idx)
                by_class[CLASS_NAMES[int(class_id)]].update(
                    precision=float(p), recall=float(r), map50=float(map50), map50_95=float(map_all))
            checkpoints[label]["by_class"] = by_class

            source = [str(dataset / row["image"]) for row in val]
            results = detector.predict(source=source, device=0, imgsz=training["imgsz"],
                                       conf=0.001, iou=0.7, max_det=30, verbose=False)
            pages = []
            for row, inference in zip(val, results, strict=True):
                if Path(inference.path) != dataset / row["image"]:
                    raise ValueError("Prediction is not from requested validation page")
                fields = [{key: field[key] for key in ("class_id", "class_name", "bbox_xyxy")}
                          for field in row["fields"]]
                predictions = [{"class_id": int(cls), "class_name": CLASS_NAMES[int(cls)],
                                "confidence": confidence, "bbox_xyxy": box}
                               for cls, confidence, box in zip(inference.boxes.cls.tolist(),
                                                               inference.boxes.conf.tolist(),
                                                               inference.boxes.xyxy.tolist(), strict=True)]
                compared, misses = compare(fields, [p for p in predictions if p["confidence"] >= 0.25])
                pages.append({"image": row["image"], "width": row["width"], "height": row["height"],
                              "page_type": row["page_type"], "fields": fields, "predictions": compared,
                              "missed_field_indices": misses,
                              "low_confidence_preview": [p for p in predictions if p["confidence"] < 0.25][:8]})
    with (files / "results.csv").open(newline="", encoding="utf-8-sig") as source:
        history = [{key.strip(): float(value) for key, value in row.items()}
                   for row in csv.DictReader(source)]
    if len(history) != config_data["epochs"] or any(not isfinite(value) for row in history for value in row.values()):
        raise ValueError("Unexpected epoch count or non-finite epoch metrics")
    checks = {"checkpoints": checkpoints, "history": history, "inference_confidence": 0.25,
              "preview_confidence": 0.001, "max_boxes_per_image": 30, "matching_iou": 0.5, "pages": pages}
    write_json(experiment / "validation-metrics.json", checks)
    probes = [read_json(p) for p in sorted((experiment / "probes").glob("*/training.json"))]
    probes = [p for p in probes if p["status"] in {"probe_completed", "cuda_oom"} and
              (p["status"] == "cuda_oom" or p.get("parameters_changed", False))]
    write_html(experiment, run_folder, training, config_data, stats, checks, probes)
    return {"checkpoints": checkpoints, "history": history,
            "validation_predictions": sum(len(p["predictions"]) for p in pages),
            "validation_missed": sum(len(p["missed_field_indices"]) for p in pages),
            "validation_false_positive": sum(pred["status"] == "false_positive"
                                             for page in pages for pred in page["predictions"])}


def _rect(field, color, label):
    x0, y0, x1, y1 = field["bbox_xyxy"]
    return (f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{x1-x0:.2f}" height="{y1-y0:.2f}" '
            f'stroke="{color}"/><text x="{x0:.2f}" y="{max(30,y0-8):.2f}" fill="{color}">{escape(label)}</text>')


def write_html(root, folder, training, config, stats, validation, probes):
    intro = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Waybill Analyzer · YOLOv8n smoke</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
h2{margin-top:2rem} a{color:#93defd} table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:.35rem;border-bottom:1px solid #53677d}
figure{margin:.75rem 0} figure>img{max-width:100%}.scan{position:relative}.scan img{width:100%;height:auto;display:block}
.scan svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke} svg text{font:bold 30px system-ui;paint-order:stroke;stroke:#0c1320;stroke-width:6px}
pre{white-space:pre-wrap;overflow-wrap:anywhere} .scroll{overflow:auto}
</style></head><body><main><h1>Пробное обучение YOLOv8n</h1>
<p>Три эпохи проверяют работу конвейера. Validation содержит две страницы одного PDF. Сканы доступны только локально.</p>"""
    parts = [intro, '<h2>GPU и настройки</h2>']
    device = training["environment"]
    parts.append(f'<p>{escape(device["gpu"])} · CUDA {escape(device["cuda"])} · AMP активен · '
                 f'{training["finite_losses"]} конечных шагов.</p>')
    parts.append('<table><thead><tr><th>Режим</th><th>Результат</th><th>CUDA allocated / reserved, МиБ</th>'
                 '<th>nvidia-smi, МиБ</th><th>Шаг, мс</th></tr></thead><tbody>')
    for item in [*probes, training]:
        mode = f'{item["mode"]} {item["imgsz"]} × batch {item["batch"]}'
        allocated, reserved = (item[key] / 1024**2 for key in ("torch_peak_allocated_bytes", "torch_peak_reserved_bytes"))
        parts.append(f'<tr><td>{mode}</td><td>{escape(item["status"])}</td><td>{allocated:.0f} / {reserved:.0f}</td>'
                     f'<td>{item["nvidia_smi"]["peak_used_mib"]}</td><td>{item["median_step_ms"] or "—"}</td></tr>')
    parts.append('</tbody></table><details><summary>Фактические настройки и цепочки преобразований</summary><pre>'
                 + escape(str(config) + "\n\n" + str(training["transforms"])) + '</pre></details>')
    parts.append('<h2>Размеры рамок на train</h2><table><thead><tr><th>imgsz</th>'
                 '<th>Медианная высота, px</th><th>Сторона &lt;8 px</th><th>Сторона &lt;16 px</th></tr></thead><tbody>')
    for size in RESOLUTIONS:
        item = stats["overall"]["letterbox"][str(size)]
        n8, n16 = (item["below_px"][n]["either"]["count"] for n in ("8", "16"))
        parts.append(f'<tr><td>{size}</td><td>{item["pixels"]["height"]["median"]:.2f}</td><td>{n8}</td><td>{n16}</td></tr>')
    parts.append(f'</tbody></table><p><a href="{folder}/object-statistics.json">Размеры и площади по классам</a></p>')
    parts.append(f'<h2>Функции потерь и метрики</h2><figure><img src="{folder}/run/results.png" alt="Графики обучения"></figure>')
    parts.append('<h2>Инференс на validation</h2><p>Зелёные рамки — совпадения, жёлтые — пропуски, красные — ложные '
                 'детекции. Порог confidence 0,25. Совпадения проверены по классу и IoU ≥ 0,5.</p>')
    for i, page in enumerate(validation["pages"], 1):
        missed = set(page["missed_field_indices"])
        src = "../../datasets/waybill-v1/" + page["image"]
        preds = page["predictions"]
        parts.append(f'<h3>Страница {i} · {escape(page["page_type"])}</h3><p>Пропусков {len(missed)} · '
                     f'ложных детекций {sum(p["status"]=="false_positive" for p in preds)}</p>'
                     f'<div class="scan"><img src="{src}" alt="Оригинал validation {i}" loading="lazy">'
                     f'<svg viewBox="0 0 {page["width"]} {page["height"]}" aria-label="Рамки">')
        for position, field in enumerate(page["fields"]):
            color = "#ffd166" if position in missed else "#7dd3fc"
            parts.append(_rect(field, color, field["class_name"] + (" · пропуск" if position in missed else " · эталон")))
        for pred in preds:
            color = "#86efac" if pred["status"] == "matched" else "#fb7185"
            parts.append(_rect(pred, color, f'{pred["class_name"]} {pred["confidence"]:.2f}'))
        parts.append('</svg></div>')
        if page["low_confidence_preview"]:
            parts.append('<details><summary>Диагностические кандидаты с confidence ниже 0,25</summary>'
                         f'<div class="scan"><img src="{src}" alt="Диагностика validation {i}" loading="lazy">'
                         f'<svg viewBox="0 0 {page["width"]} {page["height"]}">')
            for pred in page["low_confidence_preview"]:
                parts.append(_rect(pred, "#c4b5fd", f'{pred["class_name"]} {pred["confidence"]:.3f}'))
            parts.append('</svg></div></details>')
    parts.append('<p><a href="validation-metrics.json">Метрики, результаты по классам и координаты</a></p></main></body></html>')
    (root / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Review a completed detector smoke run")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--run-folder", required=True)
    args = parser.parse_args()
    import json

    print(json.dumps(report(args.dataset, args.experiment, args.run_folder), indent=2))


if __name__ == "__main__":
    main()
