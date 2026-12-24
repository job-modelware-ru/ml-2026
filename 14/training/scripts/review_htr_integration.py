import argparse
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from training.dataset.format import read_json, sha256, write_json
from training.scripts.detector_data import audit_dataset
from training.scripts.ocr_baseline import image_rgb, prediction, summary
from training.scripts.report_detector import _rect, compare


def invoke(pdf, output, extra=()):
    command = [sys.executable, "-m", "app.worker", "recognize-pdf", "--pdf", str(pdf),
               "--output-dir", str(output), *extra]
    with (output.parent / "diagnostics.log").open("ab") as log:
        process = subprocess.run(command, cwd="/app", stdout=subprocess.PIPE, stderr=log)
    if process.returncode:
        raise RuntimeError(f"Worker recognize-pdf exited with {process.returncode}")
    observed = json.loads(process.stdout)
    if observed != read_json(output / "result.json"):
        raise ValueError("Worker stdout differs from saved JSON")
    return observed


def eligible_pdfs(raw, active):
    # Hash membership protects the split before any PDF is parsed or rendered.
    result = {}
    for path in raw.glob("*.pdf"):
        digest = sha256(path)
        if digest in active:
            if digest in result:
                raise ValueError("Duplicate eligible PDF")
            result[digest] = path
    if result.keys() != active.keys():
        raise ValueError("Missing development PDF")
    return result


def review(dataset, raw, reference, output, report_only=False):
    rows, _ = audit_dataset(dataset, inspect_test=False)
    active = defaultdict(list)
    for row in rows:
        if row["split"] in ("train", "val"):
            active[row["document"]].append(row)
    pdfs = dict.fromkeys(active) if report_only else eligible_pdfs(raw, active)
    prior = read_json(reference / "detected.json")["0.04,0.08"]
    expected = defaultdict(list)
    for page in prior:
        for detection in page["detections"].values():
            expected[detection["page_id"]].append(detection)
    if not report_only:
        output.mkdir(exist_ok=False)
    totals = {split: Counter() for split in ("train", "val")}
    timings, results = [], defaultdict(lambda: defaultdict(list))
    examples = defaultdict(list)
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Waybill Analyzer · HTR в Worker</title>
<style>body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
a{color:#93defd}.scan{position:relative}.scan img{width:100%;display:block}.scan svg{position:absolute;inset:0;width:100%;height:100%}
rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}svg text{font:bold 30px system-ui;paint-order:stroke;stroke:#0c1320;stroke-width:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr));gap:.5rem}figure{padding:.5rem;margin:0;background:#1b2733}
figure img{max-width:100%;min-height:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{border:1px solid #53677d;padding:.5rem;margin:.5rem 0}
</style></head><body><main><h1>Распознавание полей путевых листов</h1>
<p>Реальные Train и Validation. Зелёный — primary, фиолетовый — candidate, голубой — фактический кроп,
жёлтый — пропущенный эталон. Исходный текст и все кандидаты требуют ручной проверки.</p>
<p><a href="verification.json">Результаты проверки и метрики</a></p>''']
    for i, (digest, source) in enumerate(sorted(pdfs.items(), key=lambda item: (active[item[0]][0]["split"] != "val", item[0]))):
        id_ = f"document-{i+1:02d}"
        folder = output / id_
        report = read_json(folder / "result.json") if report_only else invoke(source, folder)
        if any(report[field] != "ready" for field in ("page_model_status", "field_model_status", "text_model_status")):
            raise ValueError("One of the experimental models is unavailable")
        if not report["cuda_models_resident"]:
            raise ValueError("Both models were not resident on CUDA")
        if report["padding"] != {"horizontal_padding": 0.04, "vertical_padding": 0.08}:
            raise ValueError("Unexpected crop padding")
        pages = sorted(active[digest], key=lambda row: row["page_number"])
        split = pages[0]["split"]
        counts = totals[split]
        counts.update(documents=1, pages=len(pages), groups=len(report["groups"]))
        timings.append({"document": id_, "split": split, "pages": len(pages),
                        "time_ms": report["processing_time_ms"], "peak_reserved_bytes": report["cuda_peak_reserved_bytes"],
                        "peak_allocated_bytes": report["cuda_peak_allocated_bytes"]})
        ids = [p["classification"]["page_id"] for p in report["pages"]]
        grouped = [id_ for group in report["groups"] for id_ in group["page_ids"]]
        if ids != grouped or len(ids) != len(set(ids)) or len(ids) != len(pages):
            raise ValueError("Pages lost in grouping")
        counts.update(complete_groups=sum(g["grouping_status"] == "complete" for g in report["groups"]))
        parts.append(f'<h2>{id_} · {split} · {len(pages)} стр.</h2><p>{report["processing_time_ms"]/1000:.2f} с · '
                     f'{len(report["groups"])} групп · пик PyTorch {report["cuda_peak_reserved_bytes"]/1024**2:.0f} МиБ</p>')
        for origin, actual in zip(pages, report["pages"], strict=True):
            render_page_review(parts, counts, folder, dataset, origin, actual, expected, results[split], examples)
        print(f"Verified {id_} ({split}), {len(pages)} pages", flush=True)
    if report_only:
        failure = read_json(output / "missing-model" / "result.json")
    else:
        validation_pdf = next(pdfs[d] for d in pdfs if active[d][0]["split"] == "val")
        failure = invoke(validation_pdf, output / "missing-model", ("--htr-model-dir", "/nonexistent-htr-bundle"))
    if failure["text_model_status"] != "model_missing" or not all(
        r["recognition_status"] == "not_processed" and "model_missing" in r["warnings"]
        for p in failure["pages"] for r in p["recognitions"]
    ):
        raise ValueError("Missing HTR model handling is invalid")
    expected_counts = {"train": (5, 30), "val": (1, 2)}
    for split, counts in totals.items():
        if (counts["documents"], counts["pages"]) != expected_counts[split] or counts["failed"]:
            raise ValueError("Incomplete end-to-end verification")
    stats = {"counts": totals, "timings": timings, "metrics": {
        split: {mode: summary(pairs) for mode, pairs in scopes.items()} for split, scopes in results.items()},
        "missing_model_check": "passed", "test_used": False}
    write_json(output / "verification.json", stats)
    parts.append("<h2>Примеры заполненности по ручной разметке</h2>")
    for state, caption in (("filled", "Заполненные поля"), ("empty", "Пустые поля")):
        parts.append(f'<h3>{caption}</h3><div class="grid">' + "".join(examples[state]) + "</div>")
    parts.append("</main></body></html>")
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")


def render_page_review(parts, counts, folder, dataset, origin, actual, expected, pairs_by_scope, examples):
    classification = actual["classification"]
    if classification["page_id"] != origin["sample_id"] or classification["page_index"] != origin["page_number"]:
        raise ValueError("Worker page identity mismatch")
    counts["classified_correctly"] += classification["page_type"] == origin["page_type"]
    if classification["page_type"] != origin["page_type"]:
        raise ValueError("Page classification differs from known side")
    dets = actual["detections"]
    original = image_rgb(dataset / origin["image"])
    recs = {r["detection_id"]: r for r in actual["recognitions"]}
    crops = {c["detection_id"]: c for c in actual["crops"]}
    if len(recs) != len(dets) or len(crops) != len(dets) or len(actual["recognitions"]) != len(dets):
        raise ValueError("Lost a detection, crop or recognition")
    previous = sorted(expected[classification["page_id"]], key=geometry)
    ordered = sorted(dets, key=geometry)
    counts.update(primary=sum(d["confidence_group"] == "primary" for d in dets),
                  candidates=sum(d["confidence_group"] == "candidate" for d in dets), crops=len(crops))
    counts["reference_count"] += len(previous)
    counts["different_detection_count"] += abs(len(previous)-len(ordered))
    for d, old in zip(ordered, previous):
        r = recs[d["detection_id"]]
        same = geometry(d) == geometry(old) and crops[d["detection_id"]]["crop_bbox_xyxy"] == old["crop_bbox_xyxy"]
        counts["same_geometry"] += same
        counts["same_confidence"] += same and d["confidence"] == old["confidence"]
        counts["same_text"] += same and r["raw_text"] == old["recognition"]["text"]
    fields = origin["fields"]
    for group in ("primary", "all"):
        selected = [d for d in dets if group == "all" or d["confidence_group"] == "primary"]
        matched, misses = compare(fields, selected)
        paired = {}
        for match in matched:
            idx = match["matched_field"]
            if idx is not None:
                paired[idx] = recs[match["detection_id"]]
        for index, truth in enumerate(fields):
            row = paired.get(index)
            metric_row = ({"text": "", "status": "missing", "time_ms": None} if row is None else
                          {"text": row["raw_text"] or "", "status": "ok" if row["raw_text"] is not None else "error",
                           "time_ms": row["processing_time_ms"]})
            pairs_by_scope[group].append((truth, prediction(metric_row, truth["transcription"])))
        counts["misses_" + group] += len(misses)
    src = "../../datasets/waybill-v1/" + origin["image"]
    recognition_ms = sum(r["processing_time_ms"] for r in recs.values())
    parts.append(f'<h3>Страница {origin["page_number"]} · {classification["page_type"]}</h3>'
                 f'<p>YOLO {actual["detector_time_ms"]:.0f} мс · HTR {recognition_ms:.0f} мс · '
                 f'пропущено {len(misses)}</p><p>{escape(", ".join(actual["warnings"]))}</p>'
                 f'<div class="scan"><img src="{src}" loading="lazy" alt="Исходная страница">'
                 f'<svg viewBox="0 0 {actual["width"]} {actual["height"]}">')
    for index in misses:
        parts.append(_rect(fields[index], "#ffd166", fields[index]["class_name"]))
    for d in dets:
        crop = crops[d["detection_id"]]
        r = recs[d["detection_id"]]
        left, top, right, bottom = crop["crop_bbox_xyxy"]
        assert np.array_equal(image_rgb(folder / crop["image"]), original[top:bottom, left:right])
        assert r["crop_id"] == crop["crop_id"] and r["page_id"] == classification["page_id"]
        assert r["class_id"] == d["class_id"] and r["class_name"] == d["class_name"]
        assert r["recognition_confidence"] is None and r["requires_manual_review"]
        counts[r["recognition_status"]] += 1
        counts[r["occupancy_status"]] += 1
        color = "#86efac" if d["confidence_group"] == "primary" else "#c4b5fd"
        parts.append(_rect({"bbox_xyxy": crop["crop_bbox_xyxy"]}, "#7dd3fc", ""))
        parts.append(_rect(d, color, f'{d["class_name"]} {d["confidence"]:.3f}'))
    parts.append('</svg></div><details><summary>Кропы, кандидаты и сравнение с эталоном</summary><div class="grid">')
    by_id = {d["detection_id"]: d for d in dets}
    for match in matched:
        id_ = match["detection_id"]
        d, r, crop = by_id[id_], recs[id_], crops[id_]
        path = folder.name + "/" + crop["image"]
        index = match["matched_field"]
        truth = fields[index] if index is not None else None
        exact = truth is not None and (truth["transcription"] or "") == r["raw_text"]
        comparison = ("Без эталонной пары" if truth is None else
                      f'Эталон {truth["state"]} · {escape(truth["transcription"] or "∅")} · '
                      f'{"совпадение" if exact else "расхождение"}')
        card = (f'<figure><figcaption>{d["class_name"]} · {d["confidence_group"]} · {d["confidence"]:.3f}</figcaption>'
                f'<a href="{path}"><img src="{path}" loading="lazy" alt="Кроп поля"></a>'
                f'<pre>{escape(r["raw_text"] or "∅")}</pre><p>{comparison}</p>'
                f'<p>{r["recognition_status"]} · {r["occupancy_status"]} · {r["processing_time_ms"]:.1f} мс</p>'
                f'<p>{escape(", ".join(d["warnings"] + r["warnings"]))}</p></figure>')
        parts.append(card)
        if truth is not None and len(examples[truth["state"]]) < 6:
            examples[truth["state"]].append(card)
    parts.append('</div></details>')


def geometry(row):
    return (row["class_id"], row["confidence_group"], *row["bbox_xyxy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review offline Worker HTR on Train and Validation")
    for name in ("dataset", "raw", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    review(args.dataset, args.raw, args.reference, args.output, args.report_only)
