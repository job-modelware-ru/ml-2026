from html import escape
import json


def write_report(root, pages):
    folder = root / "review"
    folder.mkdir()
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waybill Analyzer · Синтетический пилот</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:76rem;padding:1rem}
a{color:#8fddfb} details{border:1px solid #53677d;border-radius:.5rem;padding:.7rem;margin:1rem 0}
summary{cursor:pointer;font-weight:bold}.scan{position:relative}.scan img{width:100%;height:auto;display:block}
.scan svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
rect{fill:none;stroke:#aa0043;stroke-width:2;vector-effect:non-scaling-stroke}
text{font:18px system-ui;paint-order:stroke;stroke:white;stroke-width:4;fill:#9d003d}
table{width:100%;border-collapse:collapse} th,td{text-align:left;padding:.3rem;border-bottom:1px solid #546477}
pre{white-space:pre-wrap;overflow-wrap:anywhere} .scroll{overflow:auto}
</style></head><body><main><h1>Пилот синтетических путевых листов</h1>
<p>Искусственные значения. Цветные рамки показывают области, записанные в YOLO и OCR.</p>''']
    for i, page in enumerate(pages):
        img = "../" + page["image"]
        width, height = page["width"], page["height"]
        title = f'{page["sample_id"]} · {page["page_type"]}'
        opened = " open" if i < 2 else ""
        aug = " · аугментация" if page["augmentation"] else ""
        parts.append(f'<details{opened}><summary>{escape(title)}{aug}</summary>'
                     f'<p><a href="{img}">Открыть PNG в полном размере</a></p><div class="scan">'
                     f'<img src="{img}" width="{width}" height="{height}" loading="lazy" alt="{escape(title)}">'
                     f'<svg viewBox="0 0 {width} {height}" aria-label="Рамки полей">')
        for field in page["fields"]:
            x0,y0,x1,y1 = field["bbox_xyxy"]
            parts.append(f'<rect x="{x0:.3f}" y="{y0:.3f}" width="{x1-x0:.3f}" height="{y1-y0:.3f}"/>'
                         f'<text x="{x0:.3f}" y="{y0-6:.3f}">{escape(field["class_name"])}</text>')
        parts.append('</svg></div><div class="scroll"><table><thead><tr><th>Класс</th><th>Текст</th>'
                     '<th>Состояние</th><th>Тип</th><th>Координаты XYXY, px</th></tr></thead><tbody>')
        for f in page["fields"]:
            coords = ", ".join(f"{v:.2f}" for v in f["bbox_xyxy"])
            parts.append(f'<tr><td>{f["class_id"]} · {escape(f["class_name"])}</td>'
                         f'<td>{escape(f["transcription"] or "—")}</td><td>{escape(f["state"])}</td>'
                         f'<td>{escape(f["text_type"])}</td><td>{coords}</td></tr>')
        params = {name: page[name] for name in ("document_seed", "page_seed", "augmentation", "business_error")}
        parts.append('</tbody></table></div><details><summary>Параметры</summary><pre>'
                     + escape(json.dumps(params, indent=2)) + '</pre></details></details>')
    parts.append('</main></body></html>')
    (folder / "index.html").write_text("\n".join(parts), encoding="utf-8")
