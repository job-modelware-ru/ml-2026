from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile

from training.annotation.workflow import HEX_DIGEST, WorkflowError, image_size, stable_key


PAGE_TYPES = {"front", "back", "unknown"}
STATES = {"filled", "empty", "unreadable"}
TEXT_TYPES = {"handwritten", "printed", "mixed", "not_applicable"}
REGION_CONTROLS = {"field_state", "text_type", "transcription"}


def _choice(result, allowed):
    choices = result.get("value", {}).get("choices")
    valid = (isinstance(choices, list) and len(choices) == 1
             and isinstance(choices[0], str) and choices[0] in allowed)
    return choices[0] if valid else None


def _bbox(result, width, height, issue):
    if (result.get("original_width"), result.get("original_height")) != (width, height):
        issue("inconsistent_image_dimensions")
    value = result.get("value", {})
    if result.get("image_rotation", 0) != 0 or value.get("rotation", 0) != 0:
        issue("rotated_annotation")
        return None
    numbers = [value.get(name) for name in ("x", "y", "width", "height")]
    if any(type(number) not in (int, float) or not math.isfinite(number) for number in numbers):
        issue("invalid_bbox")
        return None
    x, y, w, h = numbers
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 100 + 1e-8 or y + h > 100 + 1e-8:
        issue("bbox_out_of_bounds")
        return None
    return [x * width / 100, y * height / 100,
            min(width, (x + w) * width / 100), min(height, (y + h) * height / 100)]


def _field(rectangle, attrs, width, height, classes, issue):
    bbox = _bbox(rectangle, width, height, issue)
    labels = rectangle.get("value", {}).get("rectanglelabels")
    name = labels[0] if isinstance(labels, list) and len(labels) == 1 else None
    if not isinstance(name, str) or name not in classes:
        issue("unknown_class")
        return None
    state = _choice(attrs.get("field_state", {}), STATES)
    kind = _choice(attrs.get("text_type", {}), TEXT_TYPES)
    transcription = attrs.get("transcription", {}).get("value", {}).get("text", [])
    text = None
    if not isinstance(transcription, list) or len(transcription) > 1 or any(
        not isinstance(value, str) for value in transcription
    ):
        issue("invalid_transcription")
    elif transcription:
        text = transcription[0] if transcription[0].strip() else None
    if state is None:
        issue("missing_or_invalid_field_state")
    if kind is None:
        issue("missing_or_invalid_text_type")
    if state == "filled" and not text:
        issue("missing_filled_transcription")
    if state in ("empty", "unreadable") and text:
        issue(f"unexpected_{state}_transcription")
    if (state == "empty" and kind != "not_applicable") or (state == "filled" and kind == "not_applicable"):
        issue("inconsistent_text_type")
    if state == "unreadable":
        issue("unreadable_region", "warning")
    if bbox is None:
        return None
    return {"region_id": rectangle["id"], "class_id": classes[name], "class_name": name,
            "bbox_xyxy": bbox, "state": state, "text_type": kind, "transcription": text}


def parse_annotation(annotation, width, height, classes, issue):
    rects, attrs, page_choices = {}, {}, {}
    results = annotation.get("result")
    if not isinstance(results, list):
        issue("invalid_annotation_result")
        results = []
    for result in results:
        if not isinstance(result, dict):
            issue("invalid_annotation_result")
            continue
        name, region = result.get("from_name"), result.get("id")
        expected = {"field": "rectanglelabels", "page_type": "choices", "needs_review": "choices",
                    "field_state": "choices", "text_type": "choices", "transcription": "textarea"}
        if name not in expected or result.get("type") != expected[name] or result.get("to_name") != "image":
            issue("unexpected_control")
            continue
        if not isinstance(result.get("value"), dict):
            issue("invalid_result_value")
            continue
        if name in ("field", *REGION_CONTROLS) and (not isinstance(region, str) or not region):
            issue("missing_region_id")
            continue
        if name == "field":
            if region in rects:
                issue("duplicate_region_id")
            else:
                rects[region] = result
        else:
            target = attrs.setdefault(region, {}) if name in REGION_CONTROLS else page_choices
            if name in target:
                issue("duplicate_control")
            else:
                target[name] = result

    page_type = _choice(page_choices.get("page_type", {}), PAGE_TYPES)
    if page_type is None:
        issue("missing_or_invalid_page_type")
    elif page_type == "unknown":
        issue("unknown_page_type", "warning")
    needs_review = False
    if "needs_review" in page_choices:
        values = page_choices["needs_review"]["value"].get("choices", [])
        if values not in ([], ["review"]):
            issue("invalid_needs_review")
        needs_review = values == ["review"]
    if needs_review:
        issue("page_needs_review", "warning")
    if attrs.keys() - rects.keys():
        issue("orphaned_region_attributes")
    fields, seen = [], set()
    for region, rectangle in rects.items():
        field = _field(rectangle, attrs.get(region, {}), width, height, classes, issue)
        if field is None:
            continue
        key = (field["class_id"], *(round(coordinate, 3) for coordinate in field["bbox_xyxy"]))
        if key in seen:
            issue("duplicate_class_bbox")
        seen.add(key)
        fields.append(field)
    return {"annotation_id": annotation.get("id"), "page_type": page_type,
            "needs_review": needs_review, "fields": fields}


def _signature(parsed):
    fields = [{key: value for key, value in field.items() if key != "region_id"} for field in parsed["fields"]]
    return (parsed["page_type"], parsed["needs_review"], sorted(json.dumps(field, sort_keys=True) for field in fields))


def validate_tasks(tasks, schema, originals, media_folder="originals"):
    classes = {item["name"]: item["id"] for item in schema["classes"]}
    pages, issues, keys = [], [], set()
    for task in tasks:
        page_errors = []
        task_id = task.get("id")

        def issue(code, level="error", task_id=task_id):
            issues.append({"task_id": task_id, "severity": level, "code": code})
            if level == "error":
                page_errors.append(code)

        data = task.get("data") or {}
        key = data.get("task_key", "")
        width, height = data.get("image_width"), data.get("image_height")
        if not isinstance(key, str) or not HEX_DIGEST.fullmatch(key) or key in keys:
            issue("invalid_or_duplicate_task_key")
            continue
        keys.add(key)
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            issue("invalid_image_dimensions")
            continue
        if (data.get("annotation_schema_version") != schema["schema_version"]
                or data.get("image") != f"/data/local-files/?d={media_folder}/{key}.png"
                or not isinstance(data.get("source_document_id"), str)
                or not isinstance(data.get("source_sha256"), str)
                or not HEX_DIGEST.fullmatch(data["source_sha256"])
                or type(data.get("page_number")) is not int or type(data.get("page_count")) is not int
                or not 1 <= data["page_number"] <= data["page_count"]
                or stable_key(data["source_sha256"], data["page_number"]) != key):
            issue("invalid_source_metadata")
        try:
            path = originals / f"{key}.png"
            if path.is_symlink():
                raise WorkflowError("Unexpected media symlink")
            png = path.read_bytes()
            if image_size(png) != (width, height):
                issue("inconsistent_image_dimensions")
            if hashlib.sha256(png).hexdigest() != data.get("image_sha256"):
                issue("inconsistent_image_hash")
        except (OSError, WorkflowError):
            issue("original_png_unavailable")
        annotations = [entry for entry in task.get("annotations", []) if not entry.get("was_cancelled", False)]
        parsed = [parse_annotation(entry, width, height, classes, issue) for entry in annotations]
        if len(parsed) > 1:
            same = all(_signature(entry) == _signature(parsed[0]) for entry in parsed[1:])
            issue("repeated_identical_annotations" if same else "conflicting_annotations",
                  "warning" if same else "error")
        if not parsed:
            issue("unannotated_page", "warning")
        pages.append({
            "task_id": task_id, "status": "invalid" if page_errors else "annotated" if parsed else "unannotated",
            "source": data, "annotation": parsed[0] if parsed else None,
        })
    return pages, issues


def yolo_line(field, width, height):
    x0, y0, x1, y1 = field["bbox_xyxy"]
    values = ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
              (x1 - x0) / width, (y1 - y0) / height)
    return f"{field['class_id']} " + " ".join(f"{value:.8f}" for value in values)


def issue_summary(issues):
    counts = Counter(item["severity"] for item in issues)
    return {"errors": counts["error"], "warnings": counts["warning"],
            "issue_codes": dict(Counter(item["code"] for item in issues))}


def write_export(output, raw, tasks, schema, originals, media_folder="originals"):
    if output.exists():
        raise WorkflowError("Export path already exists")
    pages, issues = validate_tasks(tasks, schema, originals, media_folder)
    summary = {"tasks": len(tasks), "exported_pages": sum(row["status"] == "annotated" for row in pages),
               **issue_summary(issues)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".annotation-export-") as directory:
        staged = Path(directory)
        (staged / "yolo").mkdir()
        (staged / "label-studio.json").write_bytes(raw)
        (staged / "canonical.json").write_text(json.dumps({
            "annotation_schema_version": schema["schema_version"], "classes": schema["classes"], "pages": pages,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        (staged / "validation.json").write_text(json.dumps({
            "summary": summary, "issues": issues,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        page_rows, ocr_rows = [], []
        for page in pages:
            if page["status"] != "annotated":
                continue
            data, annotation = page["source"], page["annotation"]
            key, width, height = data["task_key"], data["image_width"], data["image_height"]
            lines = [yolo_line(field, width, height) for field in annotation["fields"]]
            (staged / "yolo" / f"{key}.txt").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            page_rows.append({**data, "page_type": annotation["page_type"],
                              "needs_review": annotation["needs_review"]})
            ocr_rows.extend({"task_key": key, **field} for field in annotation["fields"])
        (staged / "pages.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                                    for row in page_rows), encoding="utf-8")
        (staged / "fields.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                                     for row in ocr_rows), encoding="utf-8")
        staged.rename(output)
    return summary
