from html import escape
from pathlib import Path

import cv2

from training.dataset.format import write_json
from training.scripts.detector_data import CLASS_NAMES
from training.scripts.report_detector import _rect


def _plots(review, results):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for name, keys in (
        ("loss", [(f"{split}/{loss}_loss", f"{label} {loss}")
                  for split, label in (("train", "Train"), ("val", "Validation"))
                  for loss in ("box", "cls", "dfl")]),
        ("metrics", [("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50–95"),
                     ("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall")]),
    ):
        figure, axes = plt.subplots((len(keys)+1)//2, 2, figsize=(11, 3.2*((len(keys)+1)//2)),
                                    layout="constrained")
        for axis, (key, title) in zip(axes.flat, keys, strict=True):
            for experiment, result in results.items():
                history = result["history"]
                axis.plot([row["epoch"] for row in history], [row[key] for row in history],
                          label=experiment.upper())
            axis.set(title=title, xlabel="Epoch")
            axis.grid(alpha=0.25)
            axis.legend()
        figure.savefig(review / f"{name}.png", dpi=140)
        plt.close(figure)


def _crop(image, box, path):
    import math

    h, w = image.shape[:2]
    x0, y0 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    x1, y1 = min(w, math.ceil(box[2])), min(h, math.ceil(box[3]))
    crop = image[y0:y1, x0:x1]
    if not crop.size or not cv2.imwrite(str(path), crop):
        raise ValueError("Could not save an evaluation crop")
    return f'<a href="crops/{path.name}"><img src="crops/{path.name}" loading="lazy" alt="Фрагмент поля"></a>'


def _number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def _page_overlay(page, title, source):
    parts = [f'<figure><figcaption>{escape(title)}</figcaption><div class="scan"><img src="{source}" '
             f'alt="{escape(title)}" loading="lazy"><svg viewBox="0 0 {page["width"]} {page["height"]}">']
    missed = set(page["missed"])
    for i, f in enumerate(page["fields"]):
        color = "#ffd166" if i in missed else "#7dd3fc"
        parts.append(_rect(f, color, f["class_name"] if i in missed else ""))
    for p in page["primary_predictions"]:
        color = "#86efac" if p["status"] == "matched" else "#fb7185"
        parts.append(_rect(p, color, f'{p["class_name"]} {p["confidence"]:.2f}'))
    parts.append('</svg></div></figure>')
    return "".join(parts)


def write_review(dataset, root, results):
    review = root / "review"
    crops = review / "crops"
    crops.mkdir(parents=True, exist_ok=False)
    _plots(review, results)
    summary = {k: {key: v[key] for key in ("metrics", "thresholds", "inference", "by_class", "checkpoints")}
               for k, v in results.items()}
    write_json(review / "comparison.json", summary)
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Waybill Analyzer · E1 и E2</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
h2{margin-top:2rem} a{color:#93defd} table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:.35rem;border-bottom:1px solid #53677d}
figure{margin:.75rem 0}.scan{position:relative}.scan img,.plot{width:100%;height:auto;display:block}
.scan svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}svg text{font:bold 30px system-ui;paint-order:stroke;stroke:#0c1320;stroke-width:6px}
.pair,.crops{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,18rem),1fr));gap:.8rem}
.crops figure{background:#1b2733;padding:.45rem}.crops img{max-width:100%;min-height:1.75rem;height:auto}
details{border:1px solid #53677d;border-radius:.4rem;padding:.45rem;margin:.5rem 0}
summary{cursor:pointer}.scroll{overflow:auto}
</style></head><body><main><h1>Сравнение E1 и E2</h1>
<p>Validation содержит две страницы одного PDF и десять эталонных областей. Это предварительная оценка.</p>
<h2>Метрики и ресурсы</h2><div class="scroll"><table><thead><tr><th>Модель</th><th>Эпохи</th><th>Precision</th><th>Recall</th>
<th>mAP50</th><th>mAP50–95</th><th>TP / FP / FN</th><th>F1 при 0,25</th><th>Инференс сред. / мед., мс</th>
<th>Полный запуск, с</th><th>Пик GPU, МиБ</th></tr></thead><tbody>''']
    for name, result in results.items():
        m, t, s, r = result["metrics"], result["thresholds"]["0.25"], result["inference"], result["training"]
        metrics = "".join(f'<td>{_number(m["metrics/"+key+"(B)"])}</td>'
                          for key in ("precision", "recall", "mAP50", "mAP50-95"))
        parts.append(f'<tr><td>{name.upper()}</td><td>{r["epochs_completed"]}</td>{metrics}'
                     f'<td>{t["tp"]} / {t["fp"]} / {t["fn"]}</td><td>{_number(t["f1"])}</td>'
                     f'<td>{s["mean_ms"]:.1f} / {s["median_ms"]:.1f}</td><td>{r["elapsed_seconds"]:.1f}</td>'
                     f'<td>{r["nvidia_smi"]["peak_used_mib"]}</td></tr>')
    parts.append('</tbody></table></div><p>Precision и Recall в общей таблице рассчитаны валидатором Ultralytics. '
                 'Для TP, FP, FN и F1 используется одинаковый confidence ≥0,25, NMS IoU 0,70 и жадное сопоставление '
                 'по классу и IoU ≥0,50. Время инференса включает чтение PNG и постобработку.</p>')
    parts.append('<h2>Динамика обучения</h2><img class="plot" src="loss.png" alt="Функции потерь">'
                 '<img class="plot" src="metrics.png" alt="Precision, Recall и mAP">')
    parts.append('<h2>Классы</h2><table><thead><tr><th>Класс</th><th>Эталонов</th><th>E1 AP50</th>'
                 '<th>E1 AP50–95</th><th>E2 AP50</th><th>E2 AP50–95</th></tr></thead><tbody>')
    for cls in CLASS_NAMES:
        e1, e2 = (results[name]["by_class"][cls] for name in ("e1", "e2"))
        parts.append(f'<tr><td>{cls}</td><td>{e1["support"]}</td>' +
                     "".join(f'<td>{_number(r[ap])}</td>' for r in (e1,e2) for ap in ("ap50","ap50_95")) + '</tr>')
    parts.append('</tbody></table><h2>Чувствительность к confidence</h2><table><thead><tr><th>Порог</th>'
                 '<th>E1 TP / FP / FN</th><th>E2 TP / FP / FN</th></tr></thead><tbody>')
    for threshold in results["e1"]["thresholds"]:
        parts.append(f'<tr><td>{threshold}</td>' + "".join(
            '<td>' + " / ".join(str(results[name]["thresholds"][threshold][k]) for k in ("tp","fp","fn")) + '</td>'
            for name in ("e1", "e2")) + '</tr>')
    parts.append('</tbody></table><h2>Страницы и увеличенные кропы</h2><p>Голубой — эталон, жёлтый — пропуск, '
                 'зелёный — совпадение, красный — ложная детекция. Оценка чернил по Otsu служит визуальным '
                 'ориентиром, её значение зависит от линий бланка и фона.</p>')
    for i, (e1, e2) in enumerate(zip(results["e1"]["pages"], results["e2"]["pages"], strict=True), 1):
        assert e1["image"] == e2["image"]
        source = "../../../datasets/waybill-v1/" + e1["image"]
        image = cv2.imread(str(dataset / e1["image"]))
        if image is None:
            raise ValueError("Could not decode validation page")
        parts.append(f'<h3>Страница {i} · {e1["page_type"]}</h3><div class="pair">')
        parts.extend(_page_overlay(page, exp, source) for page, exp in ((e1,"E1"),(e2,"E2")))
        parts.append('</div>')
        for j, field in enumerate(e1["fields"]):
            parts.append(f'<details><summary>{field["class_name"]}</summary><div class="crops"><figure>'
                         '<figcaption>Эталон</figcaption>' +
                         _crop(image, field["bbox_xyxy"], crops / f"{i}-{j}-ref.png") + '</figure>')
            for page, exp in ((e1, "e1"), (e2, "e2")):
                match = next((p for p in page["primary_predictions"] if p["matched_field"] == j), None)
                parts.append(f'<figure><figcaption>{exp.upper()}</figcaption>')
                if match is None:
                    parts.append(f'<p>Пропуск, лучший IoU своего класса {page["nearest"][j]["best_iou_correct_class"]:.3f}</p>')
                else:
                    loc = match["localization"]
                    parts.append(f'<p>Confidence {match["confidence"]:.3f} · IoU {match["iou"]:.3f} · '
                                 f'покрытие {loc["reference_coverage"]:.1%} · площадь ×{loc["area_ratio"]:.2f} · '
                                 f'доп. захват соседних полей {len(loc["neighbor_spill"])}</p>' +
                                 _crop(image, match["bbox_xyxy"], crops / f"{i}-{j}-{exp}.png"))
                parts.append('</figure>')
            parts.append('</div></details>')
    parts.append('<p><a href="comparison.json">Метрики, отступы IoU и контрольные суммы</a> · '
                 '<a href="../e1-baseline-v1/validation-metrics.json">Подробный E1</a> · '
                 '<a href="../e2-augmentation-v1/validation-metrics.json">Подробный E2</a></p></main></body></html>')
    (review / "index.html").write_text("\n".join(parts), encoding="utf-8")
