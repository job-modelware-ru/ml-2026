from html import escape


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def metric_line(stats):
    return (f'n={stats["n"]}, заполнено {stats["filled"]}, пусто {stats["empty"]} · '
            f'CER {pct(stats["cer"])} · WER {pct(stats["wer"])} · '
            f'Exact {pct(stats["exact_match"])} · Empty {pct(stats["empty_accuracy"])}')


def render_result(row):
    result = escape(row["text"]) or "∅"
    scores = ", ".join(f'{v["score"]:.3f}' for v in row["segments"]) or "—"
    edits = row.get("score", {}).get("char_edits", {})
    chars = row.get("score", {}).get("chars", 0)
    error = f' · CER {pct(sum(edits.values())/chars)}' if chars else ""
    return (f'<pre>{result}</pre><p>{escape(row["status"])} · score {scores} · {row["time_ms"]:.1f} мс'
            f'{error} · замены {edits.get("substitutions", 0)}, удаления {edits.get("deletions", 0)}, '
            f'вставки {edits.get("insertions", 0)}</p>')


def create_report(output, samples, trials, detected, meta, metrics):
    winner = meta["selection"]
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waybill Analyzer · OCR/HTR</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
a{color:#93defd} img{max-width:100%;height:auto} pre{white-space:pre-wrap;overflow-wrap:anywhere}
details{border:1px solid #53677d;border-radius:.4rem;padding:.65rem;margin:.5rem 0}summary{cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,16rem),1fr));gap:.8rem}
figure{margin:0;padding:.6rem;background:#1b2733} td,th{padding:.35rem;text-align:left;border-bottom:1px solid #53677d}
</style></head><body><main><h1>Исследование распознавания полей</h1>
<p>Локальный отчёт с реальными данными. Только Train и Validation. Сравнение моделей ограничено EasyOCR.
Лицензия на русскую TrOCR не подтверждена.</p>''']
    parts.append(f'<p>Выбор по Train — <strong>{escape(winner)}</strong>.</p>')
    parts.append('<p><a href="metrics.json">Все метрики и срезы по классам</a> · '
                 '<a href="metadata.json">Метаданные эксперимента</a></p>')
    parts.append('<h2>Эталонные кропы</h2><table><thead><tr><th>Вариант</th><th>Train</th>'
                 '<th>Validation</th></tr></thead><tbody>')
    for key, values in metrics["reference"].items():
        parts.append(f'<tr><th>{escape(key)}</th><td>{metric_line(values["train"])}</td>'
                     f'<td>{metric_line(values["val"])}</td></tr>')
    parts.append('</tbody></table><h2>Типичные ошибки</h2>')
    for split, groups in metrics["diagnostics"].items():
        for label, stats in groups.items():
            parts.append(f'<p>{split} · {label} · {metric_line(stats)}</p>')
    parts.append('<h2>Кропы детектора и отступы</h2>')
    for padding, splits in metrics["detected"].items():
        for split, groups in splits.items():
            for name, result in groups.items():
                if name == "candidates_independent":
                    parts.append(f'<p>{padding} · {split} · все кандидаты отдельно · '
                                 f'{metric_line(result["matched"])} · без пары {result["unmatched_detections"]} · '
                                 f'лишние непустые {result["unmatched_with_text"]}</p>')
                    continue
                parts.append(f'<p>{padding} · {split} · {name} · {metric_line(result["end_to_end"])} · '
                             f'пропуски {result["end_to_end"]["missing"]} · лишние непустые '
                             f'{result["unmatched_with_text"]} · покрытие ниже 95% {result["coverage_under_95"]} · '
                             f'захваты соседних областей {result["neighboring_fields_added"]}</p>')
    links = {}
    for padding, pages in detected.items():
        for page in pages:
            for pair in page["comparisons"]["all"]["pairs"]:
                det = page["detections"][pair["detection_id"]]
                if pair["sample_id"] is not None:
                    links.setdefault(pair["sample_id"], []).append((padding, pair, det))
    for split in ("val", "train"):
        parts.append(f'<h2>{split} · отдельные примеры</h2>')
        for sample in (s for s in samples if s["split"] == split):
            id_ = sample["sample_id"]
            ref = escape(sample["transcription"] or "") or "∅"
            picked = trials[winner][id_]
            parts.append(f'<details><summary>{id_} · {sample["class_name"]} · {sample["state"]} · '
                         f'{sample["text_type"]} · {picked["status"]}</summary>'
                         f'<a href="{sample["crop_path"]}"><img src="{sample["crop_path"]}" '
                         f'alt="Исходный кроп" loading="lazy"></a><p>Эталон</p><pre>{ref}</pre>'
                         f'<p>EasyOCR · {escape(winner)}</p>{render_result(picked)}<div class="grid">')
            methods = dict.fromkeys(key.split("/")[1] for key in trials)
            for method in methods:
                path = sample["crop_path"] if method == "P0" else f"preprocessed/{method}/{id_}.png"
                parts.append(f'<figure><figcaption>{method}</figcaption><a href="{path}">'
                             f'<img src="{path}" alt="{method}" loading="lazy"></a>')
                for key in (k for k in trials if k.split("/")[1] == method):
                    parts.append(f'<p>{escape(key)}</p>{render_result(trials[key][id_])}')
                parts.append('</figure>')
            for padding, pair, det in links.get(id_, []):
                path = det["crop_path"]
                parts.append(f'<figure><figcaption>YOLO {padding} · {det["confidence_group"]} · '
                             f'IoU {pair["iou"]:.2f} · покрытие {pair["coverage"]:.1%}</figcaption>'
                             f'<a href="{path}"><img src="{path}" alt="Кроп YOLO" loading="lazy"></a>'
                             f'<p>{det["bbox_xyxy"]} → {det["crop_bbox_xyxy"]}</p>'
                             f'{render_result(det["recognition"])}</figure>')
            parts.append('</div></details>')
    parts.append('<h2>Неподтверждённые детекции</h2>')
    for padding, pages in detected.items():
        parts.append(f'<details><summary>Отступ {padding}</summary><div class="grid">')
        for page in pages:
            for pair in page["comparisons"]["all"]["pairs"]:
                if pair["sample_id"] is None:
                    det = page["detections"][pair["detection_id"]]
                    path = det["crop_path"]
                    parts.append(f'<figure><figcaption>{page["split"]} · {det["class_name"]} · '
                                 f'{det["confidence_group"]}</figcaption><a href="{path}">'
                                 f'<img src="{path}" alt="Кроп YOLO" loading="lazy"></a>'
                                 f'{render_result(det["recognition"])}</figure>')
        parts.append('</div></details>')
    parts.append('</main></body></html>')
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")
