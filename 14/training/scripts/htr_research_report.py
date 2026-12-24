from difflib import SequenceMatcher
from html import escape
from pathlib import Path
import os
from urllib.parse import quote

from training.scripts.ocr_baseline_report import metric_line, pct


def diff(reference, text):
    a = reference or ""
    b = text or ""
    parts = []
    for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in {"replace", "delete"}:
            parts.append(f"<del>{escape(a[i:j])}</del>")
        if tag in {"replace", "insert"}:
            parts.append(f"<ins>{escape(b[k:l])}</ins>")
        if tag == "equal":
            parts.append(escape(a[i:j]))
    return "".join(parts) or "∅"


def img(path, name):
    escaped = escape(quote(path, safe="/-._,"))
    return f'<figure><figcaption>{escape(name)}</figcaption><a href="{escaped}"><img src="{escaped}" loading="lazy" alt="{escape(name)}"></a></figure>'


def inference(row, reference):
    edits = row["score"]["char_edits"]
    chars = row["score"]["chars"]
    cer = sum(edits.values()) / chars if chars else None
    counts = "/".join(str(edits.get(key, 0)) for key in ("substitutions", "deletions", "insertions"))
    return (f'<pre>{escape(row["text"]) or "∅"}</pre><pre>{diff(reference, row["text"])}</pre>'
            f'<p>CER {pct(cer)} · Exact {row["score"]["exact"]} · S/D/I {counts} · {row["time_ms"]:.1f} мс</p>')


def report(output, baseline, samples, trials, easy, metrics, meta, pilot):
    selected = f'{meta["preprocessing"]}/beams{meta["generation"]["num_beams"]}'
    prefix = Path(os.path.relpath(baseline, output)).as_posix()
    parts = ["""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Waybill Analyzer · HTR</title>
<style>
body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
a{color:#93defd} img{max-width:100%;height:auto} pre{white-space:pre-wrap;overflow-wrap:anywhere}
details{border:1px solid #53677d;border-radius:.4rem;padding:.65rem;margin:.5rem 0}summary{cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,16rem),1fr));gap:.8rem}
figure{margin:0;padding:.6rem;background:#1b2733} td,th{padding:.35rem;text-align:left;border-bottom:1px solid #53677d}
ins{background:#235033}del{background:#6b393b}
</style></head><body><main><h1>Исследование кириллической HTR</h1>
<p>Train и Validation. В локальном отчёте содержатся реальные кропы и транскрипции.</p>
<p><a href="metrics.json">Все метрики</a> · <a href="metadata.json">Метаданные</a></p>"""]
    parts.append(f'<p>Выбор по Train — {escape(selected)}, {meta["precision"]}. Пик резерва PyTorch '
                 f'{meta["peak_reserved_bytes"]/1024**2:.0f} МиБ.</p><h2>Пробный запуск</h2>')
    for precision, value in pilot.items():
        if "metrics" in value:
            parts.append(f'<p>{precision} · {metric_line(value["metrics"])} · '
                         f'{value["metrics"]["median_ms"]:.1f} мс · пик резерва '
                         f'{value["peak_reserved_bytes"]/1024**2:.0f} МиБ</p>')
        else:
            parts.append(f'<p>{precision} · {escape(value["status"])}</p>')
    parts.append('<h2>Ручные кропы и сравнение с EasyOCR</h2>')
    for key, splits in metrics["reference"].items():
        for split, result in splits.items():
            parts.append(f'<p>{key} · {split} · {metric_line(result)} · {result["median_ms"]:.1f} мс · '
                         f'ложный текст на пустых {result["empty_with_text"]} · пропуски {result["filled_no_text"]}</p>')
    for split, result in metrics["comparison_with_easyocr"].items():
        parts.append(f'<p>{split} · Δ CER {result["cer_points"]:+.1f} п.п. · '
                     f'Δ Exact Match {result["exact_match_points"]:+.1f} п.п. · '
                     f'Δ Empty Accuracy {result["empty_accuracy_points"]:+.1f} п.п.</p>')
    parts.append('<h2>Классы и типы текста</h2>')
    for split, result in metrics["reference"][selected].items():
        for group in ("by_class", "by_text_type"):
            for name, stats in result[group].items():
                parts.append(f'<p>{split} · {name} · {metric_line(stats)}</p>')
    parts.append('<h2>YOLO + HTR</h2>')
    for padding, splits in metrics["detected"].items():
        for split, groups in splits.items():
            for mode in ("primary", "all"):
                result = groups[mode]
                stat = result["end_to_end"]
                parts.append(f'<p>{padding} · {split} · {mode} · {metric_line(stat)} · '
                             f'пропуски {stat["missing"]} · лишние непустые {result["unmatched_with_text"]} · '
                             f'захваты соседних областей {result["neighboring_fields_added"]}</p>')
    for split in ("val", "train"):
        parts.append(f"<h2>{split} · отдельные примеры</h2>")
        for sample in (s for s in samples if s["split"] == split):
            id_ = sample["sample_id"]
            ref = sample["transcription"]
            parts.append(f'<details><summary>{id_} · {sample["class_name"]} · {sample["state"]} · '
                         f'{sample["text_type"]}</summary><p>Эталон</p><pre>{escape(ref or "") or "∅"}</pre>'
                         f'{img(prefix + "/" + sample["crop_path"], "Исходный кроп")}'
                         f'<p>EasyOCR</p>{inference(easy[id_], ref)}<div class="grid">')
            for key, predictions in trials.items():
                if id_ not in predictions:
                    continue
                method = key.split("/")[0]
                relative = f"preprocessed/{method}/{id_}.png"
                if (output / relative).is_file():
                    parts.append(f'<section>{img(relative, key)}{inference(predictions[id_], ref)}</section>')
                else:
                    parts.append(f'<section><p>{key}</p>{inference(predictions[id_], ref)}</section>')
            parts.append("</div></details>")
    parts.append("</main></body></html>")
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")
