from html import escape

import cv2

from training.scripts.detector_data import CLASS_NAMES
from training.scripts.report_detector import _rect
from training.scripts.training_review import _crop, _number


def _plots(root, results, meta):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    for axis, (key, title) in zip(axes.flat, (
        ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
        ("fp", "False positives"), ("mean_coverage", "Mean reference coverage"),
        ("possibly_clipped", "Potentially clipped matches"),
    ), strict=True):
        for model, values in meta["confidence_tables"].items():
            axis.plot([float(t) for t in values], [row[key] for row in values.values()],
                      label=model.upper(), marker=".", linewidth=1)
        axis.set(xscale="log", xlabel="Confidence", title=title)
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(root / "confidence.png", dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for axis, key, title in zip(axes, ("metrics/mAP50-95(B)", "metrics/recall(B)"), ("mAP50–95", "Recall"), strict=True):
        for model, item in results.items():
            history = item["history"]
            axis.plot([row["epoch"] for row in history], [row[key] for row in history], label=model.upper())
        axis.set(xlabel="Epoch", title=title)
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(root / "history.png", dpi=140)
    plt.close(figure)


def _count(s):
    return f'{s["tp"]} / {s["fp"]} / {s["fn"]}'


def write_review_html(root, dataset, results, meta, panels):
    crops = root / "crops"
    crops.mkdir()
    _plots(root, results, meta)
    threshold = meta["preliminary_e2_threshold"]
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Waybill Analyzer · Дополнительная проверка</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
h2{margin-top:2rem} a{color:#93defd} table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:.35rem;border-bottom:1px solid #53677d}
figure{margin:.75rem 0}.scan{position:relative}.scan img,.plot{width:100%;height:auto;display:block}
.scan svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}svg text{font:bold 30px system-ui;paint-order:stroke;stroke:#0c1320;stroke-width:6px}
.pair,.crops{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,16rem),1fr));gap:.8rem}
.crops figure{background:#1b2733;padding:.45rem}.crops img{max-width:100%;min-height:1.75rem;height:auto}
details{border:1px solid #53677d;border-radius:.4rem;padding:.45rem;margin:.5rem 0}
summary{cursor:pointer}.scroll{overflow:auto}
</style></head><body><main><h1>Дополнительная проверка детектора</h1>
<p>Validation · две страницы одного PDF · десять областей. Основные подсчёты выполнены при NMS IoU 0,70 и совпадении класса с IoU ≥ 0,50.</p>''',
             f'<p>Предварительный порог на validation E2 — {threshold:g}. Измерения относятся к этому PDF.</p>',
             '<h2>Сравнение моделей</h2><table><thead><tr><th>Модель</th><th>Эпохи</th><th>mAP50 / 50–95</th>'
             '<th>TP / FP / FN при 0,25</th><th>На рабочем пороге</th><th>Инференс, медиана мс</th>'
             '<th>Обучение, с</th><th>GPU, МиБ</th></tr></thead><tbody>']
    for name, result in results.items():
        m, t, s = result["metrics"], result["training"], result["inference"]
        rows = meta["confidence_tables"][name]
        parts.append(f'<tr><td>{name.upper()}</td><td>{t["epochs_completed"]}</td>'
                     f'<td>{m["metrics/mAP50(B)"]:.3f} / {m["metrics/mAP50-95(B)"]:.3f}</td>'
                     f'<td>{_count(rows["0.25"])}</td><td>{_count(rows[str(threshold)])}</td>'
                     f'<td>{s["median_ms"]:.1f}</td><td>{t["elapsed_seconds"]:.1f}</td>'
                     f'<td>{t["nvidia_smi"]["peak_used_mib"]}</td></tr>')
    parts.append('</tbody></table><img class="plot" src="history.png" alt="Динамика mAP и Recall">'
                 '<h2>Анализ confidence</h2><img class="plot" src="confidence.png" alt="Метрики по порогам">')
    for name in results:
        parts.append(f'<details><summary>{name.upper()} · все пороги</summary><div class="scroll"><table><thead><tr>'
                     '<th>Confidence</th><th>TP / FP / FN</th><th>P / R / F1</th><th>Классы</th>'
                     '<th>Покрытие</th><th>Риск обрезки</th></tr></thead><tbody>')
        for t, metrics in meta["confidence_tables"][name].items():
            coverage = _number(metrics["mean_coverage"])
            parts.append(f'<tr><td>{t}</td><td>{_count(metrics)}</td>'
                         f'<td>{metrics["precision"]:.3f} / {metrics["recall"]:.3f} / {metrics["f1"]:.3f}</td>'
                         f'<td>{metrics["found_classes"]}</td><td>{coverage}</td><td>{metrics["possibly_clipped"]}</td></tr>')
        parts.append('</tbody></table></div></details>')
    parts.append('<h2>AP по классам</h2><table><thead><tr><th>Класс</th>' +
                 "".join(f'<th>{name.upper()} AP50 / AP50–95</th>' for name in results) + '</tr></thead><tbody>')
    for cls in CLASS_NAMES:
        parts.append(f'<tr><td>{cls}</td>' + "".join(
            f'<td>{_number(r["by_class"][cls]["ap50"])} / {_number(r["by_class"][cls]["ap50_95"])}</td>'
            for r in results.values()) + '</tr>')
    parts.append('</tbody></table><h2>Проблемные классы</h2><table><thead><tr><th>Модель · класс</th>'
                 '<th>Кандидатов с 0,001</th><th>Макс. confidence класса</th><th>Макс. IoU класса / любой</th>'
                 '<th>Классы в неверных перекрытиях</th></tr></thead><tbody>')
    for model, classes in meta["problem_classes"].items():
        for name, info in classes.items():
            for f in info["reference_fields"]:
                wrong = ", ".join(f["wrong_class_overlaps_iou_ge_0.5"]) or "—"
                parts.append(f'<tr><td>{model.upper()} · {name}</td><td>{info["candidate_count_at_0.001"]}</td>'
                             f'<td>{_number(info["max_confidence_any_validation_page"])}</td>'
                             f'<td>{f["max_iou_same_class"]:.3f} / {f["max_iou_any"]:.3f}</td><td>{wrong}</td></tr>')
    parts.append('</tbody></table><h2>Контроль по стороне</h2><p>A сохраняет исходные детекции. '
                 'B добавляет предупреждения. C моделирует удаление кандидатов вне классов стороны. При unknown нет ограничений. '
                 'Классы doc_date и vehicle_model допустимы на обороте.</p>'
                 '<table><thead><tr><th>Модель</th><th>Порог</th><th>Вариант</th>'
                 '<th>TP / FP / FN</th><th>Предупреждения</th><th>Исключено в модели</th></tr></thead><tbody>')
    for name, thresholds in meta["policies"].items():
        for t, policies in thresholds.items():
            for policy, value in policies.items():
                parts.append(f'<tr><td>{name.upper()}</td><td>{t}</td><td>{policy}</td><td>{_count(value)}</td>'
                             f'<td>{value["warnings"]}</td><td>{value["removed_in_simulation"]}</td></tr>')
    parts.append('</tbody></table><h2>Страницы и увеличенные кропы</h2><p>Голубой — эталон, '
                 'жёлтый — пропуск, зелёный — совпадение, красный — ложная детекция.</p>')
    base = results["e1"]["pages"]
    for i, page in enumerate(base):
        source = "../../../datasets/waybill-v1/" + page["image"]
        image = cv2.imread(str(dataset / page["image"]))
        if image is None:
            raise ValueError("Cannot decode validation page")
        kind = meta["classifications"][i]["page_type"]
        parts.append(f'<h3>Страница {i+1} · эталон {page["page_type"]} · PageClassifier {kind}</h3>')
        for t in dict.fromkeys((0.25, threshold)):
            parts.append(f'<details{" open" if t == threshold else ""}><summary>Confidence {t:g} · рамки</summary><div class="pair">')
            for name in results:
                details = panels[name][str(t)][i]
                parts.append(f'<figure><figcaption>{name.upper()}</figcaption><div class="scan"><img src="{source}" '
                             f'alt="Страница {i+1}"><svg viewBox="0 0 {page["width"]} {page["height"]}">')
                for j, field in enumerate(page["fields"]):
                    miss = j in details["missed"]
                    parts.append(_rect(field, "#ffd166" if miss else "#7dd3fc",
                                       field["class_name"] if miss else ""))
                for p in details["predictions"]:
                    color = "#86efac" if p["status"] == "matched" else "#fb7185"
                    warning = " · сторона?" if p["unexpected_class"] else ""
                    parts.append(_rect(p, color, f'{p["class_name"]} {p["confidence"]:.3f}{warning}'))
                parts.append('</svg></div></figure>')
            parts.append('</div></details>')
        for j, field in enumerate(page["fields"]):
            parts.append(f'<details><summary>{escape(field["class_name"])} · кропы при {threshold:g}</summary>'
                         '<div class="crops"><figure><figcaption>Эталон</figcaption>' +
                         _crop(image, field["bbox_xyxy"], crops / f"{i}-{j}-ref.png") + '</figure>')
            for name in results:
                detail = panels[name][str(threshold)][i]
                match = next((p for p in detail["predictions"] if p["matched_field"] == j), None)
                parts.append(f'<figure><figcaption>{name.upper()}</figcaption>')
                if match is None:
                    parts.append('<p>Пропуск</p>')
                else:
                    loc = match["localization"]
                    parts.append(f'<p>Confidence {match["confidence"]:.3f} · IoU {match["iou"]:.3f} · '
                                 f'покрытие {loc["reference_coverage"]:.1%}</p>' +
                                 _crop(image, match["bbox_xyxy"], crops / f"{i}-{j}-{name}.png"))
                parts.append('</figure>')
            parts.append('</div></details>')
    parts.append('<p><a href="research.json">Полные метрики и размеры областей</a>')
    for model in results:
        parts.append(f' · <a href="{model}/validation-metrics.json">{model.upper()} · метрики и веса</a>')
    parts.append('</p></main></body></html>')
    (root / "index.html").write_text("\n".join(parts), encoding="utf-8")
