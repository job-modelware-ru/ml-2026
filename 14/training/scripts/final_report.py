"""Build the local stage 12 report without exposing documents outside the workspace."""
from html import escape
import json
from pathlib import Path

from training.dataset.format import read_json, write_json
from training.scripts.report_detector import compare


OUT = Path("/evaluation")
PAST = Path("/history")
NA = "—"


def num(value):
    return NA if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def text(value):
    if value is None:
        return NA
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    return escape(str(value), quote=True)


def table(headers, rows, precision=False):
    cells = lambda entries, tag: "".join(f"<{tag}>{text(num(x) if precision else x)}</{tag}>" for x in entries)
    return "<div class=table><table><thead><tr>" + cells(headers, "th") + "</tr></thead><tbody>" + "".join(
        "<tr>" + cells(row, "td") + "</tr>" for row in rows) + "</tbody></table></div>"


def details(title, value):
    return "<details><summary>" + text(title) + "</summary><pre>" + text(value) + "</pre></details>"


def ocr_metrics(row):
    return {k: row[k] for k in ("n", "filled", "empty", "cer", "wer", "exact_match", "median_ms") if k in row}


def previous_results():
    e1_e2_e3 = PAST / "yolo-training/additional-review"
    additional = read_json(e1_e2_e3 / "research.json")["confidence_tables"]
    classifier = read_json(PAST / "page-classification/metrics.json")["selected"]
    result = {"classifier": {split: classifier[split] for split in ("train", "val")},
              "svm_threshold": classifier["decision_threshold"], "detectors": {}, "ocr": {}}
    for model in ("e1", "e2", "e3"):
        nominal = read_json(e1_e2_e3 / model / "validation-metrics.json")["metrics"]
        counts = additional[model]["0.15"]
        result["detectors"][model] = {"split": "val", "pdfs": 1, "pages": 2, "boxes": 10,
                                     "stock_map50": nominal["metrics/mAP50(B)"],
                                     "stock_map50_95": nominal["metrics/mAP50-95(B)"],
                                     "fixed_0.15": {k: counts[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")}}
    for name, folder, method in (("EasyOCR", "ocr-baseline", "recognize/P0/allowlist"),
                                 ("Kansallisarkisto", "htr-research", "H3/beams1")):
        archive = read_json(PAST / folder / "metrics.json")
        result["ocr"][name] = {
            "manual": {s: ocr_metrics(archive["reference"][method][s]) for s in ("train", "val")},
            "yolo_all": {s: {k: ocr_metrics(archive["detected"]["0.04,0.08"][s]["all"][k])
                             for k in ("matched", "end_to_end")} for s in ("train", "val")},
        }
    return result


def box_svg(bbox, kind, label):
    x, y, x1, y1 = bbox
    return (f'<rect class="{kind}" x="{x}" y="{y}" width="{x1-x}" height="{y1-y}">'
            f'<title>{text(label)}</title></rect>')


def sample(page):
    fields = page["references"]
    candidates = page["predictions"]
    compared, missing = compare(fields, candidates)
    rectangles = "".join(box_svg(f["bbox_xyxy"], "reference", f["class_name"]) for f in fields)
    rectangles += "".join(box_svg(d["bbox_xyxy"], d["confidence_group"],
                                   f'{d["class_name"]} {d["confidence"]:.3f}') for d in candidates)
    reference = []
    for i, f in enumerate(fields):
        best = next((d for d in compared if d["matched_field"] == i), None)
        f_evidence = {"Эталон": f["transcription"], "Исходный HTR на ручном кропе": f["recognition"]["raw_text"],
                      "EasyOCR на ручном кропе": f["easy"]["text"], "Решение Resolver": f["resolver_typed"],
                      "Состояние выбора": f["resolver"], "Совпадение геометрии": f'IoU {best["iou"]:.3f}' if best else None,
                      "HTR в совпавшем машинном кропе": best["recognition"]["raw_text"] if best else None,
                      "EasyOCR в совпавшем машинном кропе": best.get("easy", {}).get("text") if best else None,
                      "Типизированное значение рамки": best["normalization"]["normalized_value"] if best else None}
        image = f'<img loading="lazy" src="{text(f["image"])}" alt="Ручной кроп">'
        if best and best["image"]:
            image += f'<img loading="lazy" src="{text(best["image"])}" alt="Кроп YOLO">'
        reference.append(f'<figure><figcaption>{text(f["class_name"])}</figcaption>{image}<pre>{text(f_evidence)}</pre></figure>')
    overlay = (f'<div class=scan><img loading="lazy" alt="Оригинальный PNG" src="{text(page["image"])}">'
               f'<svg viewBox="0 0 {page["width"]} {page["height"]}">{rectangles}</svg></div>')
    false_rows = [(d["class_name"], d["confidence_group"], round(d["confidence"], 4), d["recognition"]["raw_text"],
                   d["normalization"]["normalized_value"]) for d in compared if d["matched_field"] is None]
    return (f'<section><h2>Страница {page["page_number"]} · {text(page["page_type"])}</h2>'
            f'<p>Предсказано {text(page["classification"]["page_type"])}. Без совпадения {len(missing)} эталонных рамок.</p>'
            '<p>Зелёный — эталон, синий — primary, оранжевый пунктир — candidate.</p>'
            + overlay + '<div class=cards>' + "".join(reference) + "</div>"
            + "<h3>Ложные детекции при 0,01</h3>"
            + table(["Класс", "Уровень", "Confidence", "HTR", "Типизация"], false_rows) + "</section>")


def render(result, evidence, lock, validation):
    splits = result["splits"]
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Waybill Analyzer — итоговая оценка</title>
<style>
:root{color:#172439;background:#eff3f9;font:15px/1.55 system-ui,sans-serif}
body{max-width:1280px;margin:auto;padding:28px}h1,h2,h3{line-height:1.15}h1{font-size:clamp(28px,5vw,47px)}
header{background:#152139;color:#fff;padding:26px;margin-bottom:16px;border-radius:12px}header a{color:#bed5ff}
section{padding:18px 22px;margin:18px 0;background:#fff;border:1px solid #d6e0ef;border-radius:10px}
.table{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:.45rem .7rem;border-bottom:1px solid #dbe5f1}
th{background:#e8eef8}a{color:#224caa}code,pre{font:12px/1.55 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
details{margin:.5rem 0}summary{cursor:pointer;font-weight:650}.scan{position:relative;max-width:1000px}.scan img{width:100%;display:block}
.scan svg{position:absolute;inset:0;width:100%;height:100%}rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}
.reference{stroke:#106f4f}.primary{stroke:#2457c7}.candidate{stroke:#aa6000;stroke-dasharray:4 4}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,274px),1fr));gap:10px;margin-top:12px}
figure{background:#f4f7fc;padding:12px;margin:0;border-radius:7px}figcaption{font-weight:700}
figure img{max-width:100%;max-height:140px;margin:6px;vertical-align:middle;border:1px solid #bdcce1}
</style></head><body><main><header><p>DIMOND MOTORS · КОНТРОЛЬНАЯ ТОЧКА</p><h1>Итоговая оценка Waybill Analyzer</h1>
<p>Независимый Test — один ранее отложенный PDF, две страницы и десять полностью размеченных полей.</p>
<p><a href="summary.json">Метрики JSON</a> · <a href="protocol.md">Зафиксированный протокол</a> · <a href="release-lock.json">Релиз и контрольные суммы</a></p></header>''']
    parts.append("<section><h2>Датасет и релиз</h2>" + table(["Выборка","PDF","Страницы","Рамки","Заполнено"],
                   [(s,d["pdfs"],d["pages"],d["boxes"],d["filled"]) for s,d in splits.items()])
                 + details("Параметры и контрольные суммы", {k: lock[k] for k in
                           ("git_head","api_version","postgresql_revision","images","hashes","detector","page_model",
                            "htr","models","easyocr","padding","validation","class_order")}) + "</section>")
    cls = result["classification"]
    parts.append("<section><h2>Классификация и группировка Test</h2>"
                 + table(["Эталон / ответ", *cls["labels"]], [(name,*row) for name,row in zip(cls["labels"],cls["matrix"])])
                 + details("Accuracy, Precision, Recall, F1 и время", cls)
                 + details("Группировка. Независимые метки пар отсутствуют", result["grouping"]) + "</section>")
    det = result["detection"]
    dkeys = ("tp","fp","fn","precision","recall","f1","map50","map50_95")
    parts.append("<section><h2>Детекция Test</h2>"
                 + table(["Срез", *dkeys], [(m, *(d[k] for k in dkeys)) for m,d in det.items()], True)
                 + table(["Класс","Срез","GT","TP","FP","FN","Precision","Recall","F1","AP50","AP50–95"],
                         [(c,m,*(row[k] for k in ("support","tp","fp","fn","precision","recall","f1","ap50","ap50_95")))
                          for m,d in det.items() for c,row in d["by_class"].items()], True)
                 + details("Кропы и распространение ошибок", {mode: {k: result["ocr"]["htr"][mode][k]
                          for k in ("crop","fp_types","fp_with_text","fn_expected","matched_error_evidence")}
                          for mode in ("primary","all")}) + "</section>")
    labels = ["Движок / метод", "n", "CER", "WER", "Exact Match", "Верные типы", "Заполнено"]
    sections = [(f"{engine} · {stage}", row) for engine, scopes in result["ocr"].items()
                for stage, row in [("ручной",scopes["manual"]), *[(m+" · "+s,scopes[m][s])
                for m in ("primary","all") for s in ("matched","all_expected")]]]
    sections.append(("Фактический Resolver", result["resolver"]))
    parts.append("<section><h2>Распознавание и типизация Test</h2>"
                 + table(labels, [(name,stat["n"],stat["cer"],stat["wer"],stat["exact_match"],
                                   stat["typed_correct"],stat["proposed"]) for name,stat in sections], True)
                 + table(["Метод","Класс","n","CER","WER","Exact Match","Верные типы"],
                         [(name,c,v["n"],v["cer"],v["wer"],v["exact_match"],v["typed_correct"])
                          for name,stats in sections for c,v in stats["by_class"].items()], True)
                 + details("Состояния заполненности", result["occupancy"])
                 + details("Операции редактирования строк и типизация", {n: {k: m[k] for k in (
                           "char_edits","word_edits","filled_no_text","empty_with_text","normalization_states",
                           "typed_reference_available","raw_to_typed_gain")} for n,m in sections})
                 + details("Фактический Resolver", {k:v for k,v in result["resolver"].items() if k != "by_class"})
                 + "</section>")
    archive = result["historical"]
    parts.append("<section><h2>Архив Train и Validation</h2>"
                 + table(["Классификация","Страницы","Accuracy","Macro F1"], [(s,splits[s]["pages"],m["accuracy"],m["macro_f1"])
                          for s,m in archive["classifier"].items()],True)
                 + table(["YOLO","Validation рамок","mAP50 штатный","mAP50–95 штатный","TP/FP/FN при 0,15"],
                         [(m,d["boxes"],d["stock_map50"],d["stock_map50_95"],
                           "/".join(str(d["fixed_0.15"][k]) for k in ("tp","fp","fn")))
                          for m,d in archive["detectors"].items()], True)
                 + details("OCR/HTR на эталонах и одинаковых YOLO-кропах", archive["ocr"]) + "</section>")
    parts.extend(sample(page) for page in evidence)
    parts.append("<section><h2>Бизнес-валидация Test</h2>" + "".join(
        details("Правила и готовность", {k: bill[k] for k in ("validation_results", "confirmation_readiness")})
        for bill in validation["waybills"]) + "</section>")
    parts.append("<section><h2>Производительность и техническая проверка</h2>"
                 + details("Холодный и тёплый GPU-прогон", result["timings"])
                 + details("Изолированное приложение", result.get("acceptance", {})) + "</section>")
    parts.append("<section><h2>Ограничения</h2><p>Один независимый документ характеризует этот пример. "
                 "В Test отсутствуют пустые поля и эталоны unknown. Метрики с сопоставлением по эталону "
                 "приведены отдельно от предварительного заполнения. Результаты ML требуют ручной проверки. "
                 "Оценка экономии времени требует замеров операторов.</p></section></main></body></html>\n")
    return "\n".join(parts)


def main():
    report = read_json(OUT / "summary.json")
    report["historical"] = previous_results()
    report["scoring_correction"] = read_json(OUT / "evaluation-correction.json") if (
        OUT / "evaluation-correction.json").is_file() else None
    if (OUT / "acceptance/verification.json").is_file():
        report["acceptance"] = read_json(OUT / "acceptance/verification.json")
    html = render(report, read_json(OUT / "examples.json"), read_json(OUT / "release-lock.json"),
                  read_json(OUT / "test/validation.json"))
    write_json(OUT / "summary.json", report)
    (OUT / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
