"""Replay field-specific OCR policies without changing Worker or database."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
from decimal import Decimal
from html import escape
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.api.summary_engine import QUANTITIES, flag_duplicates, overview, project
from app.ml.field_candidates import FieldCandidateResolver, provisional_value
from app.ml.field_schema import canonical_classes
from app.ml.validation import ValidationEngine, load_config
from app.worker.validation import validate_input
from training.scripts.field_ocr_directory import active, compact_plate, driver_match, load_directory, model_match, plate_match
from training.scripts.ocr_metrics import aggregate, edits, score
from training.scripts.pretrained_ocr_comparison import PADDING, dump, read
from training.scripts.pretrained_ocr_report import normalize, table


CLASSES = canonical_classes()
MODES = ("current", "routing", "directory", "combined")
GROUPS = {
    "A": ("odometer_start", "odometer_end", "distance_km", "working_hours"),
    "B": ("doc_date", "departure_time", "return_time"),
    "C": ("vehicle_plate",),
    "D": ("vehicle_model", "driver_name"),
}
LABELS = {
    "current": "Текущий Resolver", "routing": "Маршрутизация", "directory": "Справочники",
    "combined": "Маршрутизация и справочники",
}


def current_decisions(fields, candidates):
    results = {}
    for name in CLASSES:
        rows = candidates[name]
        value = provisional_value(fields[name], rows)
        def equivalent(row):
            typed = row["normalization"]["normalized_value"]
            if value is None or typed is None:
                return False
            if name in {"distance_km", "working_hours"}:
                return Decimal(typed) == Decimal(value)
            return typed == value

        sources = [row for row in rows if equivalent(row)]
        candidate = max(sources, key=lambda row: row["detection"]["confidence"], default=None)
        results[name] = {
            "value": value, "detection_id": candidate["candidate_id"] if candidate else None,
            "raw": candidate["recognition"]["raw_text"] if candidate else None,
            "origin": "recognized" if candidate else None,
            "engine": "kansallisarkisto" if candidate else None,
            "reason": "current_resolver" if value is not None else fields[name].state,
        }
    return results


def route_plate(rows, paddle, previous):
    evidence = []
    for row in rows:
        key = row["candidate_id"]
        htr_raw = row["recognition"]["raw_text"]
        supplemental = paddle[key]
        evidence.append({
            "detection_id": key,
            "group": row["detection"]["confidence_group"], "detection_score": row["detection"]["confidence"],
            "htr_raw": htr_raw, "paddle_raw": supplemental["text"], "paddle_score": supplemental["engine_score"],
            "htr": normalize("vehicle_plate", htr_raw),
            "paddle": normalize("vehicle_plate", supplemental["text"]) if supplemental["status"] == "ok" else None,
        })
    primary = [r for r in evidence if r["group"] == "primary"]
    values = {row[name] for row in evidence for name in ("htr", "paddle") if row[name] is not None}
    if len(values) > 1:
        return {**previous, "value": None, "raw": None, "origin": None, "engine": None,
                "detection_id": None, "reason": "competing_valid_plates", "ocr_evidence": evidence}
    if len(primary) == 1 and values:
        row = primary[0]
        via = "htr" if row["htr"] is not None else "paddle"
        if row[via] is not None:
            return {"value": row[via], "raw": row[f"{via}_raw"], "origin": "recognized",
                    "engine": "kansallisarkisto" if via == "htr" else "paddle_cyrillic",
                    "detection_id": row["detection_id"], "reason": "engines_agree" if row["htr"] == row["paddle"]
                    else "one_valid_primary", "ocr_evidence": evidence}
    return {**previous, "ocr_evidence": evidence,
            "reason": previous["reason"] if previous["value"] is not None else "no_unambiguous_primary_plate"}


def directory_evidence(results, candidates, vehicles, drivers):
    effective_date = results["doc_date"]["value"]
    fleet, people = active(vehicles, effective_date), active(drivers, effective_date)
    matchers = {"vehicle_plate": (plate_match, fleet), "vehicle_model": (model_match, fleet),
                "driver_name": (driver_match, people)}
    for name, (matcher, entries) in matchers.items():
        decision = results[name]
        texts = [decision["raw"]] if decision["raw"] else [
            row["recognition"]["raw_text"] for row in candidates[name]
        ]
        if name == "vehicle_plate":
            texts.extend(row["paddle_raw"] for row in decision.get("ocr_evidence", ()))
        decision["directory"] = [
            {"raw": text, **matcher(text, entries)} for text in dict.fromkeys(texts) if text and entries
        ]
        if decision["value"] is not None and decision["directory"]:
            match = decision["directory"][0]["status"]
            if match in {"exact", "model_alias", "full"}:
                # Identity evidence augments an already selected value. Neither
                # canonical names nor approximate keys overwrite the OCR value.
                decision["origin"] = "directory_matched"
    return results


def snapshots(group, pages, fields, candidates, decisions, checks):
    counts = {"source_id": group["source_document_id"], "group_id": group["waybill_id"]}
    review = {name: {"effective_value": d["value"], "confirmation_status": "unconfirmed", "correction_id": None}
              for name, d in decisions.items()}
    rules = checks.validate(group, pages, fields, candidates, {}, review)
    snapshot = {"field_review": review, "fields": {n: {"state": f.state} for n, f in fields.items()},
                "field_candidates": candidates, "validation_results": rules}
    report = project({
        "snapshot": snapshot, "context": {}, "grouping_status": group["grouping_status"], "review_status": "draft",
        "id": uuid5(NAMESPACE_URL, counts["group_id"]), "source_id": uuid5(NAMESPACE_URL, counts["source_id"]),
        "run_id": uuid5(NAMESPACE_URL, counts["source_id"] + ":ocr-replay"),
    })
    return report, Counter(rule["rule_code"] for rule in rules if rule["status"] in {"warning", "failed"})


def load_experiment(baseline, pretrained, recognition):
    import json

    refs = {row["sample_id"]: row for line in (baseline / "reference.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip() for row in [json.loads(line)]}
    if Counter(r["split"] for r in refs.values()) != {"train": 150, "val": 10}:
        raise ValueError("Expected fixed Train and Validation annotations")
    partitions = {r["page_id"]: r["split"] for r in refs.values()}
    pages = read(baseline / "detected.json")[PADDING]
    crops = read(pretrained / "inputs.json")
    pad_indices = {s["id"] for s in crops if s["view"] == "yolo_h3"}
    cyrillic = read(pretrained / "cyrillic.json")["predictions"]["yolo_h3"]
    targets, paddle, numeric_map, archived = {}, {}, {}, {}
    for i, page in enumerate(pages):
        ids = {}
        for j, (detection_id, det) in enumerate(page["detections"].items()):
            key = f"p{i:02d}-{j:03d}"
            if det["split"] != partitions[det["page_id"]] or key not in pad_indices:
                raise ValueError("Unexpected detector provenance")
            ids[detection_id] = key
            archived[detection_id] = det
            if det["class_name"] == "vehicle_plate":
                paddle[detection_id] = cyrillic[key]
        numeric_map.update(ids)
        targets.update({p["detection_id"]: p["sample_id"] for p in page["comparisons"]["all"]["pairs"]})
    reports = [read(recognition / f"document-{i:02}" / "result.json") for i in range(1, 7)]
    seen = set()
    for report in reports:
        validate_input(report)
        for page in report["pages"]:
            for det in page["detections"]:
                key = det["detection_id"]
                if key in seen or archived[key]["bbox_xyxy"] != det["bbox_xyxy"]:
                    raise ValueError("Recognition and detector archives diverged")
                seen.add(key)
        if len({partitions[p["classification"]["page_id"]] for p in report["pages"]}) != 1:
            raise ValueError("Document crosses partitions")
    if seen != set(archived) or len(seen) != 369:
        raise ValueError("Recognition archive does not cover the expected detector inventory")
    return refs, partitions, reports, paddle, targets, numeric_map


def evaluated(group_refs, decisions, targets, baseline):
    rows = []
    wrong = Counter()
    for ref in group_refs:
        name, truth = ref["class_name"], ref["transcription"]
        d = decisions[name]
        linked = d["value"] is not None and targets.get(d["detection_id"]) == ref["sample_id"]
        raw = d["raw"] if linked else ""
        typed = normalize(name, truth)
        equal = linked and typed is not None and normalize(name, raw) == typed
        rows.append({"class": name, "text": raw, "reference": truth, "score": score(truth, raw),
                     "status": "ok" if linked else "missing", "typed": typed is not None,
                     "linked": linked, "correct": equal})
    for name, d in decisions.items():
        if d["value"] is None:
            wrong["abstained"] += 1
            continue
        linked = next((r for r in rows if r["class"] == name and r["linked"]), None)
        if linked is None or not linked["correct"]:
            wrong["incorrect_or_unverifiable"] += 1
            verified_wrong = linked is not None and (linked["typed"] or not linked["reference"])
            wrong["verified_wrong" if verified_wrong else "unverifiable"] += 1
            if d["value"] != baseline[name]["value"] or d["detection_id"] != baseline[name]["detection_id"]:
                wrong["wrong_new_substitutions" if verified_wrong else "unverifiable_new"] += 1
    return rows, wrong


def quality(rows):
    summary = aggregate(rows)
    correct = sum(row["correct"] for row in rows)
    filled = sum(bool(row["reference"]) for row in rows)
    typed = sum(row["typed"] for row in rows)
    issued = sum(row["linked"] for row in rows)
    summary.update(correct=correct, typed=typed, accepted_linked=issued,
                   exact=sum(bool(row["reference"]) and row["score"]["exact"] for row in rows),
                   recognized_coverage=sum(row["linked"] and bool(row["reference"]) for row in rows) / filled
                   if filled else None, normalized_recall=correct / typed if typed else None)
    return summary


def numeric_replay(hypotheses, numeric_map, targets, refs, greedy):
    rows = defaultdict(Counter)
    unmatched = Counter()
    for detection_id, key in numeric_map.items():
        if key not in hypotheses["predictions"]:
            continue
        target = targets.get(detection_id)
        if target is None:
            unmatched["crops"] += 1
            unmatched["with_hypotheses"] += bool(hypotheses["predictions"][key])
            continue
        ref = refs[target]
        stats = rows[f'{ref["split"]}/{ref["class_name"]}']
        predictions = hypotheses["predictions"][key]
        values = [normalize(ref["class_name"], text) for text in predictions]
        baseline = normalize(ref["class_name"], greedy[key]["text"])
        if ref["state"] == "empty":
            stats["empty"] += 1
            stats["typed_on_empty"] += any(v is not None for v in values)
            stats["baseline_typed_on_empty"] += baseline is not None
        else:
            expected = normalize(ref["class_name"], ref["transcription"])
            stats["filled"] += 1
            stats["unparseable_reference"] += expected is None
            stats["baseline_correct"] += expected is not None and baseline == expected
            stats["top1_correct"] += expected is not None and values[0] == expected
            stats["any_beam_correct_oracle"] += expected is not None and expected in values
    return {"samples": hypotheses["samples"], "seconds": hypotheses["seconds"], "matched": rows, "unmatched": unmatched}


def plate_errors(paddle, greedy, numeric_map, targets, refs):
    results = defaultdict(Counter)
    for detection_id, row in paddle.items():
        target = targets.get(detection_id)
        if target is None:
            continue
        ref = refs[target]
        if not ref["transcription"]:
            continue
        expected = compact_plate(ref["transcription"])
        htr = greedy[numeric_map[detection_id]]["text"]
        counts = results[ref["split"]]
        counts["matched"] += 1
        htr_value, paddle_value = (normalize("vehicle_plate", text) for text in (htr, row["text"]))
        counts["valid_agreement"] += htr_value is not None and htr_value == paddle_value
        counts["valid_conflict"] += htr_value is not None and paddle_value is not None and htr_value != paddle_value
        for engine, text in (("htr", htr), ("paddle", row["text"])):
            predicted = compact_plate(text)
            for label, amount in edits(expected, predicted).items():
                counts[f"{engine}_{label}"] += amount
            if len(expected) == len(predicted):
                counts[f"{engine}_digit_letter_confusions"] += sum(
                    (a.isdigit() and b.isalpha()) or (a.isalpha() and b.isdigit()) for a, b in zip(expected, predicted)
                )
    return results


def run(args):
    refs, splits, reports, paddle, targets, numeric_map = load_experiment(args.baseline, args.pretrained, args.recognition)
    vehicles = load_directory(args.vehicles, "vehicles") if args.vehicles else ()
    drivers = load_directory(args.drivers, "drivers") if args.drivers else ()
    config = load_config()
    resolver = FieldCandidateResolver()
    checks = ValidationEngine(config, date(2026, 12, 3))
    runs = defaultdict(lambda: {"rows": [], "counts": Counter(), "rules": Counter(),
                                "plates": Counter(), "bills": [], "correct_sources": {}})
    private = []
    for report in reports:
        page_index = {p["classification"]["page_id"]: p for p in report["pages"]}
        for group in report["groups"]:
            page_ids = set(group["page_ids"])
            pages = [page_index[key] for key in group["page_ids"]]
            split = splits[group["page_ids"][0]]
            group_refs = [ref for ref in refs.values() if ref["page_id"] in page_ids]
            fields, candidates = resolver.resolve(pages)
            before = current_decisions(fields, candidates)
            variants = {mode: deepcopy(before) for mode in MODES}
            for mode in ("routing", "combined"):
                variants[mode]["vehicle_plate"] = route_plate(candidates["vehicle_plate"], paddle, before["vehicle_plate"])
            for mode in ("directory", "combined"):
                directory_evidence(variants[mode], candidates, vehicles, drivers)
            for mode, decisions in variants.items():
                bill, warnings = snapshots(group, pages, fields, candidates, decisions, checks)
                rows, counts = evaluated(group_refs, decisions, targets, before)
                data = runs[mode, split]
                data["rows"].extend(rows)
                data["counts"].update(counts)
                data["bills"].append(bill)
                data["rules"].update(warnings)
                data["plates"][decisions["vehicle_plate"]["reason"]] += 1
                data["correct_sources"][bill.id] = {r["class"] for r in rows if r["correct"]}
                private.append({"group_id": group["waybill_id"], "split": split, "mode": mode, "decisions": decisions})
    comparisons = defaultdict(dict)
    for (mode, split), data in runs.items():
        bills, rows, counts = data["bills"], data["rows"], data["counts"]
        flag_duplicates(bills)
        fleet = overview(bills, len({bill.source_id for bill in bills}))
        accepted = len(bills) * len(CLASSES) - counts["abstained"]
        comparisons[mode][split] = {
            "quality": quality(rows),
            "classes": {name: quality([row for row in rows if row["class"] == name]) for name in CLASSES},
            "decisions": {"accepted": accepted, "abstained": counts["abstained"],
                          "incorrect_or_unverifiable": counts["incorrect_or_unverifiable"],
                          "verified_wrong": counts["verified_wrong"], "unverifiable": counts["unverifiable"],
                          "wrong_new_substitutions": counts["wrong_new_substitutions"],
                          "unverifiable_new": counts["unverifiable_new"],
                          "precision": sum(r["correct"] for r in rows) / accepted if accepted else None},
            "business_warnings": data["rules"],
            "plate_decisions": data["plates"],
            "summary": {"status": fleet.status, "waybills": fleet.waybills,
                        "known": fleet.completeness.known, "expected": fleet.completeness.expected,
                        "unidentified_waybills": fleet.unidentified_waybills,
                        "calculated_distance_inputs_verified": sum(
                            not bill.exclusions and bill.quantities["calculated_distance_km"].value is not None
                            and {"odometer_start", "odometer_end"} <= data["correct_sources"][bill.id]
                            for bill in bills
                        ),
                        "coverage": {q: {k: getattr(fleet.metrics[q], k) for k in ("included", "total", "status")}
                                     for q in QUANTITIES}},
        }
    from training.scripts.field_specialized_controls import controls

    greedy = read(args.pretrained / "kansallisarkisto.json")["predictions"]["yolo_h3"]
    result = {
        "dataset": "waybill-v1", "groups": GROUPS, "directories": {"vehicles": len(vehicles), "drivers": len(drivers)},
        "comparisons": comparisons, "controls": controls(),
        "numeric_hypotheses": numeric_replay(
            read(args.output / "numeric-hypotheses.json"), numeric_map, targets, refs,
            greedy,
        ),
        "plate_error_profile": plate_errors(paddle, greedy, numeric_map, targets, refs),
    }
    dump(args.output / "summary.json", result)
    dump(args.output / "decisions.local.json", private)
    render(args.output, result)


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def render(output, result):
    html = ["""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><title>Специализация OCR</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1280px;margin:24px auto;padding:0 18px;background:#eff4fa;color:#17233a}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:#fff}td,th{padding:.45rem;border-bottom:1px solid #d5deed;text-align:left}
th{background:#e2ebf8}details{padding:.5rem;background:white;margin:.4rem 0}summary{cursor:pointer}h2{margin-top:2rem}</style>
<h1>Специализация OCR и справочные совпадения</h1>
<p>Train и Validation на сохранённых результатах YOLO и Kansallisarkisto. Выбранный кандидат
сопоставляется с эталонной областью по сохранённой паре класса и IoU. Пустой ответ на заполненном
эталоне даёт удаления в CER. Точность среди выданных включает в знаменатель ответы без пары.</p>"""]
    dirs = result["directories"]
    html.append(f"<p>Импортировано записей автомобилей: {dirs['vehicles']}. Водителей: {dirs['drivers']}. "
                "Контрольные проверки справочников оцениваются отдельно.</p>")
    if not any(dirs.values()):
        html.append("<p>Корпоративных справочников в прогоне нет. Вариант «Справочники» повторяет "
                    "текущий Resolver, комбинированный вариант повторяет маршрутизацию.</p>")
    for split in ("train", "val"):
        html.append(f"<h2>{split}</h2>")
        rows = []
        for mode in MODES:
            entry = result["comparisons"][mode][split]
            q, d, s = entry["quality"], entry["decisions"], entry["summary"]
            rows.append([LABELS[mode], f"{q['exact']}/{q['filled']}", pct(q["cer"]), f"{q['correct']}/{q['typed']}", pct(d["precision"]),
                         pct(q["recognized_coverage"]), d["abstained"], d["wrong_new_substitutions"],
                         d["verified_wrong"], f"{s['known']}/{s['expected']}"])
            html.append(f'<details><summary>{LABELS[mode]} по классам</summary>' +
                        table(["Класс", "Exact", "CER", "Верно типизировано", "Покрытие"],
                              [[n, c["exact"], pct(c["cer"]), f"{c['correct']}/{c['typed']}", pct(c["recognized_coverage"])]
                               for n, c in entry["classes"].items()]) + "</details>")
        html.append(table(["Вариант", "Exact", "CER", "Верно типизировано", "Точность выданных", "Покрытие",
                           "Отказы", "Новые ошибочные", "Все неверные", "Доступно в сводке"], rows))
        html.append(table(["Вариант", *QUANTITIES], [
            [LABELS[mode], *[f"{m['included']}/{m['total']}" for m in
                              result["comparisons"][mode][split]["summary"]["coverage"].values()]] for mode in MODES]))
    html.append("<h2>Числовое декодирование</h2><p>Попадание в один из трёх лучей вычислено по эталону "
                "только для оценки достижимости. Лучи не участвуют в выборе или сверке итогов.</p>")
    html.append(table(["Поле", "Заполнено", "Базовый HTR", "Луч 1", "Любой луч", "Пусто", "Типизировалось на пустом"],
                      [[n, m.get("filled", 0), m.get("baseline_correct", 0), m.get("top1_correct", 0), m.get("any_beam_correct_oracle", 0),
                        m.get("empty", 0), m.get("typed_on_empty", 0)]
                       for n, m in sorted(result["numeric_hypotheses"]["matched"].items())]))
    html.append("<h2>Профиль ошибок госномеров</h2><p>Латинские омоглифы и разделители приведены "
                "к общему виду перед сравнением. Ошибки типов символов считаются на строках равной длины.</p>")
    html.append(table(["Выборка", "Совпавшие рамки", "Движок", "Замены", "Удаления", "Вставки", "Цифра и буква"], [
        [split, counts["matched"], engine, *[counts[f"{engine}_{name}"] for name in
                                              ("substitutions", "deletions", "insertions", "digit_letter_confusions")]]
        for split, counts in sorted(result["plate_error_profile"].items()) for engine in ("htr", "paddle")
    ]))
    html.append("<h2>Обезличенные проверки справочников</h2>")
    html.extend(f"<p>{escape(item)}</p>" for item in result["controls"])
    html.append("<h2>Контрольная точка</h2><p>Развёртывание требует независимой проверки на новых PDF и "
                "снимка справочников компании с периодами действия. Автоматический выбор по близости "
                "и замена чисел ради прохождения бизнес-правил не включены.</p>")
    (output / "index.html").write_text("\n".join(html) + "\n</html>\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, default=Path("/baseline"))
    cli.add_argument("--pretrained", type=Path, default=Path("/pretrained"))
    cli.add_argument("--recognition", type=Path, default=Path("/recognition"))
    cli.add_argument("--output", type=Path, default=Path("/output"))
    cli.add_argument("--vehicles", type=Path)
    cli.add_argument("--drivers", type=Path)
    run(cli.parse_args())
