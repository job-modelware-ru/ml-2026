import argparse
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from app.ml.field_cropper import FieldCropper
from app.ml.field_detector import Detection
from training.dataset.format import read_json, write_json
from training.scripts.compare_detector_runs import intersect, size
from training.scripts.detector_data import audit_dataset
from training.scripts.report_detector import _rect, compare, intersection_over_union


PADDINGS = ((0.0, 0.0), (0.04, 0.08), (0.08, 0.15))


def compare_to_e2(detections, old_predictions, cutoff):
    remaining = [p for p in old_predictions if p["confidence"] >= cutoff]
    deltas, confidences, unmatched = [], [], 0
    for detection in detections:
        same = [(intersection_over_union(detection["bbox_xyxy"], candidate["bbox_xyxy"]), i)
                for i, candidate in enumerate(remaining) if candidate["class_id"] == detection["class_id"]]
        iou, idx = max(same, default=(0.0, None))
        if iou < 0.95:
            unmatched += 1
            continue
        reference = remaining.pop(idx)
        deltas.append(max(abs(a-b) for a, b in zip(detection["bbox_xyxy"], reference["bbox_xyxy"], strict=True)))
        confidences.append(abs(detection["confidence"] - reference["confidence"]))
    return {"matched": len(deltas), "only_worker": unmatched, "only_reference": len(remaining),
            "max_bbox_delta_px": max(deltas, default=None), "max_confidence_delta": max(confidences, default=None)}


def study_padding(original, fields, primary):
    matches, _ = compare(fields, primary)
    stats = {}
    for h, v in PADDINGS:
        coverages = []
        neighbor_spill = 0
        for prediction in matches:
            if prediction["status"] != "matched":
                continue
            detection = {k: v for k, v in prediction.items() if k not in ("status", "matched_field", "iou")}
            _, crop = FieldCropper(h, v).crop(original, Detection(**detection))
            truth = fields[prediction["matched_field"]]["bbox_xyxy"]
            box = crop.crop_bbox_xyxy
            coverages.append(size(intersect(truth, box)) / size(truth))
            for other in fields:
                target = other["bbox_xyxy"]
                if target == truth:
                    continue
                delta = size(intersect(box, target)) - size(intersect(prediction["bbox_xyxy"], target))
                if delta >= 0.05 * size(target):
                    neighbor_spill += 1
        stats[f"{h:g}/{v:g}"] = {"matches": len(coverages), "mean_reference_coverage": mean(coverages) if coverages else None,
                                 "matches_under_95_percent": sum(v < 0.95 for v in coverages),
                                 "neighbor_intersections_added": neighbor_spill}
    return stats


def review(dataset, output, reference):
    rows, _ = audit_dataset(dataset, inspect_test=False)
    by_page = {row["sample_id"]: row for row in rows if row["split"] in ("train", "val")}
    reference = {row["image"]: row for row in read_json(reference)["pages"]}
    summaries = {}
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Waybill Analyzer · Интеграция детектора</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
a{color:#93defd}.scan{position:relative}.scan img{width:100%;height:auto;display:block}
.scan svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}svg text{font:bold 30px system-ui;paint-order:stroke;stroke:#0c1320;stroke-width:6px}
.crops{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,16rem),1fr));gap:.8rem}
.crops figure{background:#1b2733;padding:.45rem;margin:0}.crops img{max-width:100%;min-height:1.75rem;height:auto}
details{border:1px solid #53677d;border-radius:.4rem;padding:.45rem;margin:.5rem 0}summary{cursor:pointer}
</style></head><body><main><h1>Экспериментальный детектор в Worker</h1>
<p>Зелёный — primary, сиреневый — candidate, голубой — crop с отступом, жёлтый — эталон без primary.
Все результаты требуют ручной проверки. Локальный отчёт содержит реальные сканы.</p>''']
    for split in ("val", "train"):
        folder = output / split
        result = read_json(folder / "result.json")
        counts = Counter()
        details = []
        if result["field_model_status"] != "ready" or result["page_model_status"] != "ready":
            raise ValueError("Integration model unavailable")
        grouped = [id_ for group in result["groups"] for id_ in group["page_ids"]]
        assert grouped == [page["classification"]["page_id"] for page in result["pages"]]
        assert len(grouped) == len(set(grouped))
        parts.append(f'<h2>{split} · {len(grouped)} страниц</h2><p>{result["processing_time_ms"]:.0f} мс целиком · '
                     f'{len(result["groups"])} групп · пик PyTorch {result["cuda_peak_reserved_bytes"]/1024**2:.0f} МиБ.</p>')
        for page in result["pages"]:
            klass = page["classification"]
            row = by_page[klass["page_id"]]
            assert row["split"] == split
            assert klass["page_type"] == row["page_type"]
            bgr = cv2.imread(str(dataset / row["image"]))
            if bgr is None:
                raise ValueError("Missing validation original")
            original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            assert original.shape[:2] == (page["height"], page["width"])
            detections = page["detections"]
            crop_by_id = {crop["detection_id"]: crop for crop in page["crops"]}
            assert crop_by_id.keys() == {d["detection_id"] for d in detections}
            primary = [d for d in detections if d["confidence_group"] == "primary"]
            fields = row["fields"]
            matched, misses = compare(fields, primary)
            counts.update(primary=len(primary), candidate=len(detections)-len(primary), crops=len(crop_by_id),
                          missed_primary=len(misses), missed_all=len(compare(fields, detections)[1]),
                          tp_primary=sum(item["status"]=="matched" for item in matched))
            evidence = {"page_index": klass["page_index"], "image": row["image"], "missed_primary": len(misses)}
            if split == "val":
                evidence["reference_e2_comparison"] = compare_to_e2(
                    detections, reference[row["image"]]["predictions"], result["configuration"]["candidate_confidence"])
                evidence["padding_study"] = study_padding(original, fields, primary)
            details.append(evidence)
            num = klass["page_index"]
            src = "../../datasets/waybill-v1/" + row["image"]
            parts.append(f'<h3>Страница {num} · {escape(klass["page_type"])}</h3>'
                         f'<p>Primary {len(primary)} · candidate {len(detections)-len(primary)} · '
                         f'пропуски primary {len(misses)} · инференс {page["detector_time_ms"]:.0f} мс.</p>'
                         f'<div class="scan"><img src="{src}" alt="Оригинал страницы {num}" loading="lazy">'
                         f'<svg viewBox="0 0 {page["width"]} {page["height"]}">')
            for index in misses:
                parts.append(_rect(fields[index], "#ffd166", fields[index]["class_name"]))
            for d in detections:
                crop = crop_by_id[d["detection_id"]]
                assert crop["detection_bbox_xyxy"] == d["bbox_xyxy"]
                x0,y0,x1,y1 = crop["crop_bbox_xyxy"]
                assert 0 <= x0 < x1 <= page["width"] and 0 <= y0 < y1 <= page["height"]
                stored = cv2.imread(str(folder / crop["image"]))
                assert np.array_equal(stored, bgr[y0:y1,x0:x1])
                bx, by, ex, ey = d["bbox_xyxy"]
                assert (bx/page["width"], by/page["height"], ex/page["width"], ey/page["height"]) == tuple(d["bbox_normalized"])
                color = "#86efac" if d["confidence_group"] == "primary" else "#c4b5fd"
                parts.append(_rect({"bbox_xyxy": crop["crop_bbox_xyxy"]}, "#7dd3fc", ""))
                parts.append(_rect(d, color, f'{d["class_name"]} {d["confidence"]:.3f}'))
            parts.append('</svg></div><details><summary>Предупреждения и кропы</summary>')
            warnings = page["warnings"] + klass["warnings"]
            warnings.extend(f'{item["class_name"]}: {", ".join(item["warnings"])}'
                            for item in page["fields"] if item["warnings"])
            parts.append('<p>' + escape(" · ".join(warnings)) + '</p><div class="crops">')
            for d in detections:
                crop = crop_by_id[d["detection_id"]]
                src = split + "/" + crop["image"]
                parts.append(f'<figure><figcaption>{d["class_name"]} · {d["confidence_group"]} · '
                             f'{d["confidence"]:.3f}</figcaption><a href="{src}"><img src="{src}" '
                             f'alt="Кроп поля" loading="lazy"></a><p>{d["bbox_xyxy"]} → '
                             f'{crop["crop_bbox_xyxy"]}</p><p>{escape(", ".join(d["warnings"]))}</p></figure>')
            parts.append('</div></details>')
        summaries[split] = {"pages": len(grouped), "groups": len(result["groups"]), **dict(counts),
                            "processing_time_ms": result["processing_time_ms"],
                            "cuda_peak_allocated_bytes": result["cuda_peak_allocated_bytes"],
                            "cuda_peak_reserved_bytes": result["cuda_peak_reserved_bytes"], "details": details}
    parts.append('<p><a href="verification.json">Результаты сверки и исследования отступов</a></p></main></body></html>')
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")
    write_json(output / "verification.json", summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description="Review local document detection artifacts")
    for name in ("dataset", "output", "reference"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    review(args.dataset, args.output, args.reference)


if __name__ == "__main__":
    main()
