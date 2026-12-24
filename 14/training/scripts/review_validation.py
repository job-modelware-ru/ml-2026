import argparse
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from training.dataset.format import read_json, sha256, write_json
from training.scripts.detector_data import audit_dataset
from training.scripts.report_detector import compare
from app.ml.normalization import NormalizationEngine
from app.ml.validation import load_config


def canonical_reference(engine, truth):
    return engine.normalize({**truth, "recognition_id": "reference", "detection_id": "reference",
                             "raw_text": truth["transcription"], "recognition_status": "recognized"})


def exact_value(norm, expected):
    from decimal import Decimal

    actual = norm["normalized_value"]
    if norm["normalization_status"] != "normalized" or expected.normalization_status != "normalized":
        return False
    if expected.value_type in {"decimal_km", "duration_minutes"}:
        return Decimal(actual) == Decimal(expected.normalized_value)
    return actual == expected.normalized_value


def evaluate(candidates, fields, metrics, normalizer):
    source_by_id = {c["candidate_id"]: c for c in candidates}
    pairs, misses = compare(fields, [c["detection"] for c in candidates])
    matched = {p["matched_field"]: source_by_id[p["detection_id"]] for p in pairs if p["matched_field"] is not None}
    for i, truth in enumerate(fields):
        if not truth["transcription"]:
            continue
        counters = (metrics["all"], metrics[truth["class_name"]])
        expected = canonical_reference(normalizer, truth)
        candidate = matched.get(i)
        for stats in counters:
            stats["filled_references"] += 1
            stats["matched_filled"] += candidate is not None
            stats["unmatched_filled"] += i in misses
            if candidate is not None:
                norm = candidate["normalization"]
                raw_exact = norm["raw_text"] == truth["transcription"]
                stats["raw_exact_all"] += raw_exact
            if expected.normalization_status == "normalized":
                stats["canonical_references"] += 1
                if candidate is not None:
                    typed_exact = exact_value(norm, expected)
                    stats["raw_exact_on_canonical_references"] += raw_exact
                    stats["typed_exact"] += typed_exact
                    stats["raw_miss_typed_match"] += typed_exact and not raw_exact
                    stats["raw_match_typed_miss"] += raw_exact and not typed_exact
            else:
                stats["references_not_canonicalizable"] += 1


def cli(source, destination):
    argv = [sys.executable, "-m", "app.worker", "validate-recognition",
            "--recognition-json", str(source), "--output-json", str(destination)]
    response = subprocess.run(argv, cwd="/app", capture_output=True)
    if response.returncode:
        raise RuntimeError(f"Worker replay failed with {response.returncode}")
    result = read_json(destination)
    if result != json.loads(response.stdout):
        raise ValueError("CLI output and saved JSON differ")
    return result


def figure(candidate, location):
    norm, rec = candidate["normalization"], candidate["recognition"]
    crop = candidate["crop"]
    if crop:
        path = "../htr-integration/" + location + "/" + crop["image"]
        image = f'<a href="{escape(path, quote=True)}"><img loading="lazy" src="{escape(path, quote=True)}" alt="Кроп поля"></a>'
    else:
        image = "<p>Кроп недоступен</p>"
    return (f'<figure><figcaption>{escape(candidate["page_type"])} · '
            f'{candidate["detection"]["confidence_group"]} · {candidate["detection"]["confidence"]:.3f}</figcaption>'
            f'{image}<p>Исходный текст</p><pre>{escape(show(norm["raw_text"]))}</pre>'
            f'<p>Нормализовано</p><pre>{escape(show(norm["normalized_value"]))}</pre>'
            f'<p>Предложение</p><pre>{escape(show(norm["suggested_value"]))}</pre>'
            f'<p>{norm["normalization_status"]} · {rec["occupancy_status"]} · '
            f'{escape(", ".join(norm["warnings"]))}</p></figure>')


def show(value):
    return "∅" if value is None else str(value)


def reason_categories(rule):
    observed = set(rule["evidence"].get("unavailable_inputs", {}).values())
    reason = rule["explanation"]
    if reason in {"consecutive_history_not_verified", "duplicate_context_incomplete"}:
        observed.add("missing_history")
    elif reason in {"duration_basis_not_configured", "reference_date_required", "thresholds_not_configured"}:
        observed.add("missing_configuration")
    elif reason == "rule_disabled":
        observed.add("rule_disabled")
    elif reason == "no_candidates":
        observed.add("missing_detection")
    elif not observed or reason == "negative_odometer_difference":
        observed.add("unmet_precondition")
    return sorted(observed)


def review(dataset, recognition, output, baseline=None, manual_demo=None):
    started = perf_counter()
    dataset_rows, _ = audit_dataset(dataset, inspect_test=False)
    by_page = {p["sample_id"]: p for p in dataset_rows if p["split"] in {"train", "val"}}
    summaries = {key: Counter() for key in ("train", "val")}
    validations = {key: defaultdict(Counter) for key in summaries}
    reasons = {key: defaultdict(lambda: {"causes": Counter(), "categories": Counter(),
                                        "inputs": defaultdict(Counter), "candidate_patterns": defaultdict(Counter)})
               for key in summaries}
    readiness = {key: Counter() for key in summaries}
    quality = {key: defaultdict(Counter) for key in summaries}
    normalizer = NormalizationEngine()
    seen = set()
    output.mkdir(exist_ok=False)
    parts = ['''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Waybill Analyzer · Проверка листов</title>
<style>body{background:#121c26;color:#edf2f7;font:16px/1.5 system-ui;margin:auto;max-width:84rem;padding:1rem}
a{color:#93defd} pre{white-space:pre-wrap;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr));gap:.5rem}figure{padding:.5rem;margin:0;background:#1b2733}
figure img{max-width:100%;min-height:1rem}details{border:1px solid #53677d;padding:.5rem;margin:.5rem 0}</style></head>
<body><main><h1>Проверка путевых листов</h1>
<p>Train и Validation. Содержит реальные данные. Любой результат требует ручной проверки.
Отсутствующее значение и конфликтующие кандидаты обозначены явно.</p><p><a href="summary.json">Обезличенные метрики</a></p>''']
    for directory in sorted(recognition.glob("document-*")):
        source = directory / "result.json"
        original_digest = sha256(source)
        report = read_json(source)
        ids = {p["classification"]["page_id"] for p in report["pages"]}
        if not ids or not ids <= by_page.keys() or seen & ids:
            raise ValueError("Input must consist of unique Train and Validation pages")
        splits = {by_page[id_]["split"] for id_ in ids}
        if len(splits) != 1:
            raise ValueError("Mixed source split")
        seen.update(ids)
        split, = splits
        stats = summaries[split]
        data = cli(source, output / (directory.name + ".json"))
        if original_digest != sha256(source):
            raise ValueError("Source recognition JSON changed")
        stats.update(documents=1, pages=len(ids), waybills=len(data["waybills"]))
        stats["replay_ms"] += data["processing_time_ms"]
        parts.append(f'<h2>{directory.name} · {split} · {data["processing_time_ms"]:.2f} мс</h2>')
        for index, waybill in enumerate(data["waybills"], 1):
            state = waybill["confirmation_readiness"]
            readiness[split].update(can_confirm=int(state["can_confirm"]), can_save_draft=int(state["can_save_draft"]))
            parts.append(f'<h3>Лист {index} · {waybill["grouping_status"]}</h3>'
                         f'<details><summary>Готовность к подтверждению</summary><pre>'
                         f'{escape(json.dumps(state, ensure_ascii=False, indent=2))}</pre></details>')
            candidates = waybill["field_candidates"]
            values = waybill["fields"]
            for name, field in values.items():
                stats[f'field_{field["state"]}'] += 1
                review_state = waybill["field_review"][name]["confirmation_status"]
                parts.append(f'<details><summary>{name} · {field["state"]} · {review_state} · '
                             f'{len(candidates[name])}</summary><div class="grid">')
                for row in candidates[name]:
                    stats[row["normalization"]["normalization_status"]] += 1
                    parts.append(figure(row, directory.name))
                parts.append("</div></details>")
            by_waybill_page = defaultdict(list)
            for rows in candidates.values():
                for c in rows:
                    by_waybill_page[c["page_id"]].append(c)
            for id_ in waybill["page_ids"]:
                evaluate(by_waybill_page[id_], by_page[id_]["fields"], quality[split], normalizer)
            parts.append('<details><summary>Проверки V001–V012</summary>')
            for rule in waybill["validation_results"]:
                validations[split][rule["rule_code"]][rule["status"]] += 1
                if rule["status"] == "not_evaluated":
                    diagnostic = reasons[split][rule["rule_code"]]
                    diagnostic["causes"][rule["explanation"]] += 1
                    diagnostic["categories"].update(reason_categories(rule))
                    for field, reason in rule["evidence"].get("unavailable_inputs", {}).items():
                        diagnostic["inputs"][field][reason] += 1
                        rows = candidates[field]
                        groups = Counter(c["detection"]["confidence_group"] for c in rows)
                        sides = len({c["page_type"] for c in rows})
                        pattern = f'{reason}: primary={groups["primary"]}, candidate={groups["candidate"]}, sides={sides}'
                        diagnostic["candidate_patterns"][field][pattern] += 1
                detail = escape(json.dumps(rule["evidence"], ensure_ascii=False, indent=2))
                parts.append(f'<p>{rule["rule_code"]} · {rule["status"]} · {rule["severity"]} · '
                             f'{escape(rule["explanation"])}</p><pre>{detail}</pre>')
            parts.append("</details>")
    if seen != by_page.keys():
        raise ValueError("Incomplete Train and Validation coverage")
    config = load_config()
    before_after = None
    if baseline:
        before = read_json(baseline)
        normalization_keys = ("normalized", "unparseable", "ambiguous", "unsupported", "suspicious_text",
                              "field_missing", "field_conflicting_values")
        status_keys = ("passed", "failed", "warning", "not_evaluated")
        before_after = {}
        for split in summaries:
            row = {k: {"before": before["counts"][split].get(k, 0), "after": summaries[split][k]}
                   for k in normalization_keys}
            row.update({s: {"before": sum(v.get(s, 0) for v in before["validation"][split].values()),
                            "after": sum(v[s] for v in validations[split].values())} for s in status_keys})
            row["changed_rules"] = {code: {"before": before["validation"][split][code], "after": dict(current)}
                                    for code, current in validations[split].items()
                                    if before["validation"][split][code] != current}
            before_after[split] = row
    extra_sections = [("Итоговая конфигурация", config), ("Причины отсутствия оценки", reasons),
                      ("До и после финализации", before_after)]
    if manual_demo:
        extra_sections.append(("Пример ручного исправления и повторной проверки", read_json(manual_demo)))
    for label, detail in extra_sections:
        if detail is not None:
            parts.append(f'<details><summary>{label}</summary><pre>'
                         f'{escape(json.dumps(detail, ensure_ascii=False, indent=2))}</pre></details>')
    parts.append("</main></body></html>")
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")
    write_json(output / "summary.json", {"test_used": False, "counts": summaries, "validation": validations,
                                        "normalization_comparison": quality,
                                        "not_evaluated_reasons": reasons, "readiness": readiness,
                                        "before_after": before_after, "configuration": config,
                                        "review_runtime_seconds": perf_counter()-started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review saved Train and Validation recognition JSON")
    for name in ("dataset", "recognition", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--manual-demo", type=Path)
    args = parser.parse_args()
    review(args.dataset, args.recognition, args.output, args.before, args.manual_demo)
