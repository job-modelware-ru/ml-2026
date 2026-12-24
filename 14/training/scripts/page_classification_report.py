from html import escape
from urllib.parse import quote


def write_report(path, report, samples, predictions, groups, image_paths):
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Waybill Analyzer · Классификация страниц</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
a{color:#8fddfb} details{border:1px solid #53677d;border-radius:.5rem;padding:.7rem;margin:1rem 0}
summary{cursor:pointer;font-weight:bold}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,19rem),1fr));gap:1rem}
figure{margin:0}figure img{display:block;width:100%;height:auto;background:white}
table{width:100%;border-collapse:collapse} th,td{text-align:left;padding:.3rem;border-bottom:1px solid #546477}
.warn{color:#ffd083}.scroll{overflow:auto}
</style></head><body><main><h1>Классификация и группировка страниц</h1>
<p>Локальный отчёт по train и validation. Исходные сканы могут содержать персональные данные.</p>''']
    selected = report["selected"]
    parts.append(f'<p>Выбран {escape(selected["id"])}. Порог {selected["decision_threshold"]:.4f}. '
                 'Оценка отражает запас решения и не является вероятностью.</p>')
    parts.append('<h2>Сравнение методов</h2><div class="scroll"><table><thead><tr>'
                 '<th>Вариант</th><th>Train accuracy</th><th>Train macro F1</th><th>Val accuracy</th>'
                 '<th>Val macro F1</th><th>Медиана val, мс</th></tr></thead><tbody>')
    for trial in report["trials"]:
        t, v = trial["train"], trial["val"]
        parts.append(f'<tr><td>{escape(trial["id"])}</td><td>{t["accuracy"]:.3f}</td><td>{t["macro_f1"]:.3f}</td>'
                     f'<td>{v["accuracy"]:.3f}</td><td>{v["macro_f1"]:.3f}</td><td>{v["processing_median_ms"]:.1f}</td></tr>')
    parts.append('</tbody></table></div><p>Для HOG train показан по отложенным группам. '
                 'У группировки нет отдельной эталонной разметки.</p><h2>Предложенные группы</h2>')
    by_id = {row["sample_id"]: row for row in samples}
    aliases = {source: f"D{i:02d}" for i, source in enumerate(sorted({g.source_document_id for g in groups}), 1)}
    for group in groups:
        first = predictions[group.page_ids[0]]
        alias = f"{aliases[group.source_document_id]} / {first.page_index}"
        exceptional = group.grouping_status != "complete"
        parts.append(f'<details{" open" if exceptional else ""}><summary>{alias} · '
                     f'{escape(group.grouping_status)} · {escape(by_id[first.page_id]["split"])}</summary>')
        if group.warnings:
            parts.append('<p class="warn">' + escape(", ".join(f"{w.code} {w.reason}" for w in group.warnings)) + '</p>')
        parts.append('<div class="cards">')
        for page_id in group.page_ids:
            prediction, row = predictions[page_id], by_id[page_id]
            actual, result = row["page_type"], prediction.page_type
            score = "—" if prediction.decision_score is None else f"{prediction.decision_score:.4f}"
            error = ' <strong class="warn">Расхождение</strong>' if actual != result else ''
            warning = "" if not prediction.warnings else ' · ' + escape(", ".join(prediction.warnings))
            src = quote(image_paths[page_id], safe="/")
            parts.append(f'<figure><figcaption>Страница {prediction.page_index} · эталон {actual} · '
                         f'прогноз {result}{error}<br>{escape(prediction.method)} · оценка {score} · '
                         f'{prediction.processing_time_ms:.1f} мс{warning}</figcaption>'
                         f'<a href="{src}"><img loading="lazy" src="{src}" alt="Страница {prediction.page_index}"></a></figure>')
        parts.append('</div></details>')
    parts.append('</main></body></html>')
    path.write_text("\n".join(parts), encoding="utf-8")
