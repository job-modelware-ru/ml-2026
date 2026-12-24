"""Produce a local report from already completed, independently timed runs."""

from collections import Counter
from decimal import Decimal
from html import escape
from itertools import combinations
from statistics import median, quantiles

from app.ml.field_schema import canonical_classes
from app.ml.normalization import NormalizationEngine
from training.scripts.ocr_metrics import aggregate, score
from training.scripts.pretrained_ocr_comparison import ENGINES, PADDING, SPLITS, VIEWS, dump, read


MODELS = {
    "eslav": ("PP-OCRv5 East Slavic", "Apache-2.0", "PaddlePaddle/eslav_PP-OCRv5_mobile_rec",
              "7553801264d3379d8d2e854971989e5e26c22e03"),
    "cyrillic": ("PP-OCRv5 Cyrillic", "Apache-2.0", "PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec",
                 "712d2d65556ccc1ea7b5d2bb232b018838b6a3ab"),
    "trocr": ("Cyrillic TrOCR", "MIT в карточке, лицензия промежуточного checkpoint не подтверждена",
              "cyrillic-trocr/trocr-handwritten-cyrillic", "f3b3bd2a68767c71fc1c8e8c9915a4a43761fc01"),
    "kansallisarkisto": ("Kansallisarkisto HTR", "Apache-2.0", "Kansallisarkisto/cyrillic-large-handwritten",
                         "e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f"),
    "easyocr": ("EasyOCR", "Apache-2.0 для проекта", None, "1.7.2 / cyrillic_g2"),
    "ensemble": ("Ансамбль", "Применимы лицензии всех участников", None, "Два независимых семейства"),
}
CHECKSUMS = {
    "eslav": "f11057b05d8517868bca505271278973d706600d9dcc184cbcf5c4512091c32b",
    "cyrillic": "434dc9fa2a99fa3653e08f8cf793ae56be7dd41c35c4980e6255147cc02bbc80",
    "trocr": "eb84f2d4f7c1d5b30526e131a5293f9365bd48dcab70bdffc0256926c5d78e13",
    "kansallisarkisto": "b90967859aaad80491df4001209adf9a269ca1744a9134c20f3e0182e453da67",
    "easyocr": "48d0f3b58f28aa64651ab1032cc2d498c4de25135829668e87c14e7a07529f29",
}
ABSENT = {"text": "", "status": "missing", "time_ms": None}


def normalize(name, text):
    value = NormalizationEngine.parse_text(name, text, []).value if text else None
    if value is not None and name in {"distance_km", "working_hours"}:
        return Decimal(value)
    return value


def agree(predictions, name):
    """Vote on independently normalized texts. The reference is unavailable here."""
    votes = {}
    for engine, row in predictions.items():
        if row["status"] != "ok":
            continue
        value = normalize(name, row["text"])
        if value is not None:
            family = "paddle" if engine in {"eslav", "cyrillic"} else engine
            votes.setdefault(value, {}).setdefault(family, row["text"])
    leaders = sorted(votes.values(), key=len, reverse=True)
    if not leaders or len(leaders[0]) < 2 or (len(leaders) > 1 and len(leaders[0]) == len(leaders[1])):
        return {"text": "", "status": "abstained", "time_ms": None}
    return {"text": next(iter(leaders[0].values())), "status": "ok", "time_ms": None}


def evaluate(cases):
    rows = []
    for name, reference, row in cases:
        rows.append({**row, "reference": reference, "score": score(reference, row["text"]),
                     "expected": normalize(name, reference), "normalized": normalize(name, row["text"])})
    result = aggregate(rows)
    filled = [r for r in rows if r["reference"]]
    typed = [r for r in filled if r["expected"] is not None]
    accepted = sum(r["normalized"] is not None for r in filled)
    correct = sum(r["normalized"] == r["expected"] for r in typed)
    accepted_typed = sum(r["normalized"] is not None for r in typed)
    result.update(
        exact_count=sum(r["score"]["exact"] for r in filled),
        normalized_reference_n=len(typed),
        normalized_correct=correct,
        normalized_accuracy=correct / len(typed) if typed else None,
        normalized_precision=correct / accepted_typed if accepted_typed else None,
        normalized_precision_n=accepted_typed,
        coverage=accepted / len(filled) if filled else None,
        normalized_present=accepted,
        empty_false_normalized=sum(r["normalized"] is not None for r in rows if not r["reference"]),
        abstained=sum(r["status"] == "abstained" for r in rows),
        errors=sum(r["status"] not in {"ok", "empty", "missing", "abstained"} for r in rows),
    )
    return result


def results(cases, false_detections):
    return {
        **evaluate(cases),
        "classes": {name: evaluate([row for row in cases if row[0] == name]) for name in canonical_classes()},
        "unmatched_yolo": len(false_detections),
        "unmatched_with_text": sum(bool(r["text"]) for r in false_detections),
    }


def get_cases(view, split, group, references, comparisons, predictions):
    if view.startswith("manual"):
        return [(s["class_name"], s["transcription"], predictions[key]) for key, s in references.items()
                if s["split"] == split], []
    cases, unmatched = [], []
    for page in comparisons:
        if (page["split"], page["group"]) != (split, group):
            continue
        for pair in page["pairs"]:
            row = predictions[pair["id"]]
            ref = references.get(pair["sample_id"])
            if ref is None:
                unmatched.append(row)
            else:
                cases.append((ref["class_name"], ref["transcription"], row))
        for key in page["misses"]:
            ref = references[key]
            cases.append((ref["class_name"], ref["transcription"], ABSENT))
    expected = sum(s["split"] == split for s in references.values())
    if len(cases) != expected:
        raise ValueError("Detector replay did not cover every reference exactly once")
    return cases, unmatched


def agreement_matrix(raw, references, comparisons):
    matrices = {}
    for view in VIEWS:
        group = "reference" if view.startswith("manual") else "all"
        for split in SPLITS:
            rows = {name: get_cases(view, split, group, references, comparisons, run["predictions"][view])[0]
                    for name, run in raw.items() if name != "ensemble"}
            matrix = []
            for first, second in combinations(rows, 2):
                counts = Counter({"both_normalized": 0, "same": 0, "same_correct": 0, "same_on_empty": 0})
                for (field, reference, a), (_, _, b) in zip(rows[first], rows[second], strict=True):
                    left, right = normalize(field, a["text"]), normalize(field, b["text"])
                    if left is None or right is None:
                        continue
                    counts["both_normalized"] += 1
                    if left == right:
                        counts["same"] += 1
                        counts["same_correct"] += left == normalize(field, reference)
                        counts["same_on_empty"] += not reference
                matrix.append({"engines": [first, second], **counts})
            matrices[f"{view}/{split}"] = matrix
    return matrices


def report(output):
    truth = read(output / "evaluation.json")
    references, comparisons = truth["references"], truth["comparisons"]
    inputs = read(output / "inputs.json")
    raw = {name: read(output / f"{name}.json") for name in ENGINES if (output / f"{name}.json").exists()}
    if len(raw) >= 2:
        ensemble = {view: {} for view in VIEWS}
        for sample in inputs:
            view, key = sample["view"], sample["id"]
            votes = {name: result["predictions"][view][key] for name, result in raw.items()}
            ensemble[view][key] = agree(votes, sample["class_name"])
        raw["ensemble"] = {"predictions": ensemble, "stats": {"members": list(raw)}}
    summary = {
        "dataset": "waybill-v1", "splits": list(SPLITS), "yolo_padding": PADDING, "yolo_class_iou": 0.5,
        "input_counts": {view: dict(Counter(s["split"] for s in inputs if s["view"] == view)) for view in VIEWS},
        "models": {}, "unavailable": [name for name in ENGINES if name not in raw],
    }
    for name, run in raw.items():
        title, license_, repo, revision = MODELS[name]
        stats = {**run["stats"], "latency": {}}
        metrics = {}
        for view in VIEWS:
            predicted = run["predictions"][view]
            expected = {s["id"] for s in inputs if s["view"] == view}
            if set(predicted) != expected:
                raise ValueError(f"{name} did not process all {view} crops")
            timings = [p["time_ms"] for p in predicted.values() if p["time_ms"] is not None]
            if timings:
                stats["latency"][view] = {"n": len(timings), "median_ms": median(timings),
                                          "p95_ms": quantiles(timings, n=20, method="inclusive")[18]}
            groups = ("reference",) if view.startswith("manual") else ("primary", "all")
            metrics[view] = {split: {
                group: results(*get_cases(view, split, group, references, comparisons, predicted)) for group in groups
            } for split in SPLITS}
        summary["models"][name] = {
            "title": title, "license": license_, "repo": repo, "revision": revision, "weights_sha256": CHECKSUMS.get(name),
            "resources": stats, "metrics": metrics,
        }
    if raw:
        summary["validation_comparison"] = sorted(
            raw, key=lambda name: -summary["models"][name]["metrics"]["yolo_h3"]["val"]["all"]["normalized_correct"]
        )
    summary["pairwise_agreement"] = agreement_matrix(raw, references, comparisons)
    dump(output / "summary.json", summary)
    render(output, summary, references, raw)
    print("Report built, completed engines:", ", ".join(raw))


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def number(value):
    return "—" if value is None else f"{value:.1f}"


def table(head, rows):
    def cells(tag, items):
        return "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in items)

    return "<div class=scroll><table><thead><tr>" + cells("th", head) + "</tr></thead><tbody>" + "".join(
        "<tr>" + cells("td", values) + "</tr>" for values in rows) + "</tbody></table></div>"


def metric_row(data):
    return [data["filled"], pct(data["cer"]), pct(data["wer"]), f'{data["exact_count"]}/{data["filled"]}',
            f'{data["normalized_correct"]}/{data["normalized_reference_n"]}', pct(data["normalized_precision"]),
            f'{data["normalized_present"]}/{data["filled"]}',
            f'{data["empty_with_text"]}/{data["empty"]}', data["empty_false_normalized"], data["missing"],
            data.get("unmatched_with_text", "—"), data["errors"]]


def render(output, summary, references, raw):
    head = ["Заполнено", "CER", "WER", "Exact", "Норм. точно", "Точность среди выданных",
            "Норм. покрытие", "Текст на пустых", "Норм. на пустых", "Пропуски YOLO", "Текст без пары", "Ошибки"]
    chunks = ["""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><title>Готовые OCR для путевых листов</title>
<style>body{font:16px/1.5 system-ui,sans-serif;background:#f2f5fb;color:#14213a;margin:24px auto;padding:0 20px;max-width:1450px}
h1,h2{line-height:1.15}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white}
td,th{border-bottom:1px solid #d6e0ef;padding:8px 10px;text-align:left}th{background:#e8eef8}
summary{cursor:pointer;font-weight:650}details{margin:8px 0;padding:8px;background:#fff;border-radius:6px}
section{margin:36px 0}code{overflow-wrap:anywhere}</style>
<h1>Готовые OCR для путевых листов</h1>
<p>Train и Validation. H3 применяет CLAHE к яркости. YOLO использует сохранённые детекции,
отступы 4%/8% и сопоставление по классу при IoU ≥ 0,50. Вариант all включает кандидатов.</p>
<p>CER и WER взвешены по длине заполненных эталонов. Нормализованная точность использует
эталоны, которые проходят штатный нормализатор. Покрытие показывает долю заполненных эталонов
с нормализованным ответом. Пропуски детектора входят в знаменатель. Текст на пустых означает
любую непустую строку. Ансамбль выдаёт значение при уникальном согласии минимум двух семейств.</p>
<p>Задержка измерена на одном кропе с batch size 1. RAM — пик RSS процесса.
Пик GPU по nvidia-smi включает весь адаптер и фоновую нагрузку. Резерв PyTorch измеряется отдельно.
PaddleOCR измерен на CPU, остальные модели на CUDA. Время зависит от фоновой нагрузки.
Validation содержит один независимый PDF, семь заполненных полей и три пустых.
В Validation нет заполненных примеров для пробега и обоих показаний спидометра.</p>"""]
    for view in VIEWS:
        chunks.append(f"<section><h2>{view}</h2>")
        for split in SPLITS:
            groups = ("reference",) if view.startswith("manual") else ("primary", "all")
            for group in groups:
                chunks.append(f"<h3>{split} / {group}</h3>")
                rows, details = [], []
                for data in summary["models"].values():
                    metrics = data["metrics"][view][split][group]
                    rows.append([data["title"], *metric_row(metrics)])
                    details.append(f'<details><summary>{escape(data["title"])} по классам</summary>' +
                                   table(["Класс", *head], [[name, *metric_row(m)]
                                                           for name, m in metrics["classes"].items()]) + "</details>")
                chunks.append(table(["Движок", *head], rows))
                chunks.extend(details)
        chunks.append("</section>")
    chunks.append("<h2>Производительность и лицензии</h2>")
    rows = []
    for data in summary["models"].values():
        r = data["resources"]
        rows.append([data["title"], data["license"], r.get("device", "офлайн-согласование"),
                     *[number(r["latency"].get(view, {}).get("median_ms")) for view in VIEWS],
                     number(r.get("peak_ram_mib")), number(r.get("peak_gpu_board_mib")),
                     number(r.get("peak_torch_reserved_mib"))])
    chunks.append(table(["Модель", "Лицензия", "Устройство", *[v + " мс" for v in VIEWS],
                         "RAM МиБ", "Весь GPU МиБ", "Резерв PyTorch МиБ"], rows))
    chunks.append("<h2>Согласие движков на YOLO H3 / Validation / all</h2>")
    chunks.append(table(["Движки", "Оба нормализованы", "Совпали", "Совпали с эталоном", "Совпали на пустом"], [
        [" + ".join(row["engines"]), row["both_normalized"], row["same"], row["same_correct"], row["same_on_empty"]]
        for row in summary["pairwise_agreement"]["yolo_h3/val"]
    ]))
    if raw:
        comparison = summary["validation_comparison"]
        best = summary["models"][comparison[0]]["metrics"]["yolo_h3"]["val"]["all"]["normalized_correct"]
        leaders = [MODELS[name][0] for name in comparison
                   if summary["models"][name]["metrics"]["yolo_h3"]["val"]["all"]["normalized_correct"] == best]
        chunks.append("<h2>Рекомендация по интеграции</h2><p>Лучший результат на YOLO H3 / Validation / all: "
                      + escape(", ".join(leaders)) + f" ({best} нормализованных совпадений). "
                      "Замена движка требует проверки на дополнительных независимых PDF, включая заполненные "
                      "спидометры, пробег, пустые поля и госномера. Текущий Worker продолжает использовать "
                      "Kansallisarkisto. Интерфейс адаптеров позволяет проверить следующий кандидат отдельно.</p>")
        if "cyrillic" in raw:
            plates = summary["models"]["cyrillic"]["metrics"]["yolo_h3"]
            train = plates["train"]["all"]["classes"]["vehicle_plate"]
            val = plates["val"]["all"]["classes"]["vehicle_plate"]
            chunks.append("<p>PP-OCRv5 Cyrillic стоит проверить отдельно на госномерах. "
                          f"На Train совпало {train['normalized_correct']} из {train['normalized_reference_n']}, "
                          f"на Validation — {val['normalized_correct']} из {val['normalized_reference_n']}.</p>")
    chunks.append("<h2>Примеры с ручных кропов H3</h2><p>ФИО и госномера скрыты в примерах.</p>")
    examples = []
    for split in SPLITS:
        for name in canonical_classes():
            if name in {"driver_name", "vehicle_plate"}:
                continue
            found = next(((key, ref) for key, ref in references.items()
                          if (ref["split"], ref["class_name"]) == (split, name) and ref["transcription"]), None)
            if found:
                key, ref = found
                examples.append([split, name, ref["transcription"],
                                 *[r["predictions"]["manual_h3"][key]["text"] or "—" for r in raw.values()]])
        for key, ref in references.items():
            if ref["split"] == split and not ref["transcription"] and ref["class_name"] not in {
                "driver_name", "vehicle_plate"
            }:
                examples.append([split, ref["class_name"], "Пустое поле",
                                 *[r["predictions"]["manual_h3"][key]["text"] or "—" for r in raw.values()]])
    chunks.append(table(["Выборка", "Класс", "Эталон", *[MODELS[name][0] for name in raw]], examples))
    (output / "index.html").write_text("\n".join(chunks) + "\n</html>\n", encoding="utf-8")
