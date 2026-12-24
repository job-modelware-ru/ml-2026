"""Control records for the directory and routing policies. No document text."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from training.scripts.field_ocr_directory import active, driver_match, load_directory, model_match, plate_match


def controls():
    from training.scripts.field_specialized_ocr import route_plate

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "vehicles.csv"
        path.write_text(
            "vehicle_id,vehicle_plate,vehicle_model,aliases,valid_from,valid_to\n"
            "v1,А123ВС77,УЧЕБНЫЙ А1,уч. а1|Учебный A1,2024-01-01,2024-12-31\n"
            "v2,А128ВС77,УЧЕБНЫЙ А1,,2024-01-01,2025-12-31\n",
            encoding="utf-8",
        )
        vehicles = load_directory(path, "vehicles")
        people_path = root / "drivers.json"
        people_path.write_text(json.dumps([
            {"driver_id": "d1", "full_name": "Примеров Альфа Бета",
             "aliases": ["Примеровъ Альфа Бета"], "valid_from": "2024-01-01"},
            {"driver_id": "d2", "full_name": "Примеров Алмаз Бык", "valid_from": "2024-01-01"},
        ]), encoding="utf-8")
        drivers = load_directory(people_path, "drivers")
    fleet = active(vehicles, "2024-06-01")
    people = active(drivers, "2024-06-01")
    checks = [
        ("CSV и JSON загружаются с идентификаторами и периодами.", len(fleet) == len(people) == 2),
        ("Просроченная запись и неизвестная дата исключены.", len(active(vehicles, "2025-01-01")) == 1
         and not active(vehicles, None)),
        ("Госномер с латинскими омоглифами даёт точное совпадение.", plate_match("A123BC77", fleet)["ids"] == ["v1"]),
        ("Два близких госномера остаются неоднозначными.", plate_match("A124BC77", fleet)["status"] == "ambiguous_near"),
        ("Типичная ошибка O/0 даёт подсказку с весом 0,5.",
         plate_match("A123BC7О", active(vehicles, "2025-01-01"))["status"] == "invalid_format"
         and plate_match("А1238С77", fleet)["weighted_distance"] == 0.5),
        ("Валидный госномер вне справочника остаётся без идентификатора.",
         plate_match("Х721КУ99", fleet)["status"] == "out_of_directory"),
        ("Пустое поле без корректного шаблона не сопоставляется.", plate_match("", fleet)["status"] == "invalid_format"),
        ("Регистр, латиница и объявленный псевдоним дают модель, но одной модели соответствуют разные автомобили.",
         model_match("учебный a1", fleet)["ids"] == ["v1", "v2"] and model_match("УЧ. А1", fleet)["status"] == "model_alias"),
        ("Близкая модель остаётся диагностикой.", model_match("Учебный А2", fleet)["status"] == "ambiguous_near"),
        ("Перестановка полных компонентов ФИО и явный вариант написания работают.",
         driver_match("Бета Альфа Примеровъ", people)["ids"] == ["d1"]),
        ("Одинаковые инициалы двух водителей остаются неоднозначными.",
         driver_match("Примеров А. Б.", people)["status"] == "ambiguous"),
        ("Неполное ФИО сохраняет только справочное совпадение по инициалам.",
         driver_match("Примеров А. Б.", people[:1])["status"] == "initials"),
        ("Опечатка в ФИО остаётся подсказкой.", driver_match("Премеров Альфа Бета", people)["status"] == "near"),
    ]
    previous = {"value": None, "raw": None, "detection_id": None, "origin": None, "reason": "unresolved", "engine": None}
    row = {"candidate_id": "region", "detection": {"confidence_group": "primary", "confidence": 0.5},
           "recognition": {"raw_text": ""}}
    paddle = {"region": {"text": "A123BC77", "engine_score": 0.9, "status": "ok"}}
    result = route_plate([row], paddle, previous)
    row["recognition"]["raw_text"] = "А128ВС77"
    conflict = route_plate([row], paddle, previous)
    row["recognition"]["raw_text"] = "А123ВС77"
    agreement = route_plate([row], paddle, previous)
    row["detection"]["confidence_group"] = "candidate"
    weak = route_plate([row], paddle, previous)
    checks.extend([
        ("Корректный ответ Paddle на единственной основной рамке доступен предварительно.",
         result["engine"] == "paddle_cyrillic" and result["value"] == "А123ВС77"),
        ("Два разных валидных ответа дают отказ и сохраняют обе строки.",
         conflict["value"] is None and conflict["ocr_evidence"][0]["htr_raw"] != conflict["ocr_evidence"][0]["paddle_raw"]),
        ("Согласие движков отмечено. Слабая детекция не повышена до основной.",
         agreement["reason"] == "engines_agree" and weak["value"] is None),
    ])
    for label, valid in checks:
        if not valid:
            raise AssertionError(label)
    return [label for label, _ in checks]
