from datetime import datetime, timezone
import hashlib
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import struct
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener
import zlib

from training.annotation.validation import write_export
from training.annotation.workflow import (
    LABEL_STUDIO_URL, PROJECT_TITLE, SYNTHETIC_TITLE, NoRedirect, Studio, WorkflowError,
    atomic_write, load_schema, stable_key,
)


def synthetic_png(width=200, height=100):
    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    image = bytearray()
    for y in range(height):
        image.append(0)
        for x in range(width):
            filled = 20 <= x < 80 and 20 <= y < 60 and (x + y) % 9 < 3
            empty = (120 <= x < 160 and y in (70, 89)) or (x in (120, 159) and 70 <= y < 90)
            image.extend((55, 80, 155) if filled else (50, 50, 50) if empty else (255, 255, 255))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(image)) + chunk(b"IEND", b""))


def fixture_annotation():
    def result(region, name, kind, value):
        return {"id": region, "from_name": name, "to_name": "image", "type": kind, "value": value}

    def box(region, name, x, y, w, h):
        return {
            **result(region, "field", "rectanglelabels", {
                "x": x, "y": y, "width": w, "height": h, "rotation": 0, "rectanglelabels": [name],
            }),
            "original_width": 200, "original_height": 100, "image_rotation": 0,
        }

    return [
        result("page", "page_type", "choices", {"choices": ["front"]}),
        box("filled", "vehicle_plate", 10, 20, 30, 40),
        result("filled", "field_state", "choices", {"choices": ["filled"]}),
        result("filled", "text_type", "choices", {"choices": ["handwritten"]}),
        result("filled", "transcription", "textarea", {"text": ["SYNTHETIC"]}),
        box("empty", "doc_date", 60, 70, 20, 20),
        result("empty", "field_state", "choices", {"choices": ["empty"]}),
        result("empty", "text_type", "choices", {"choices": ["not_applicable"]}),
    ]


def _response(opener, path, body=None, headers=None):
    request = Request(LABEL_STUDIO_URL + path, data=body, headers=headers or {})
    try:
        with opener.open(request, timeout=15) as result:
            return result.status, result.headers.get("Content-Type", ""), result.read()
    except HTTPError as exc:
        return exc.code, "", b""


def check_browser_routes(tasks, project_id):
    cookies = CookieJar()
    opener = build_opener(ProxyHandler({}), NoRedirect(), HTTPCookieProcessor(cookies))
    if _response(opener, tasks[0]["data"]["image"])[0] not in (301, 302, 401, 403):
        raise WorkflowError("Anonymous browser could open local media")
    if _response(opener, "/user/login/")[0] != 200:
        raise WorkflowError("Local login page is unavailable")
    csrf = next((item.value for item in cookies if item.name == "csrftoken"), None)
    if csrf is None:
        raise WorkflowError("Login page did not issue a CSRF cookie")
    body = urlencode({
        "email": os.environ["LABEL_STUDIO_USERNAME"], "password": os.environ["LABEL_STUDIO_PASSWORD"],
        "csrfmiddlewaretoken": csrf,
    }).encode()
    code, _, _ = _response(opener, "/user/login/", body, {
        "Content-Type": "application/x-www-form-urlencoded", "Referer": LABEL_STUDIO_URL + "/user/login/",
    })
    if code not in (302, 303) or not any(cookie.name == "sessionid" for cookie in cookies):
        raise WorkflowError(f"Local login did not establish a session (HTTP {code})")
    code, content_type, _ = _response(opener, f"/projects/{project_id}/data")
    if code != 200 or "text/html" not in content_type:
        raise WorkflowError(f"Authenticated project page returned HTTP {code}")
    for task in tasks:
        expected = task["data"]
        code, content_type, pixels = _response(opener, expected["image"])
        if (code != 200 or "image/png" not in content_type
                or hashlib.sha256(pixels).hexdigest() != expected["image_sha256"]):
            raise WorkflowError(f"Authenticated image delivery did not match original (HTTP {code})")


def main():
    schema = load_schema()
    api = Studio(os.environ.get("LABEL_STUDIO_USER_TOKEN"))
    work = Path("/work")
    originals = work / "originals"
    real = api.project(PROJECT_TITLE, schema)
    real_tasks = api.tasks(real["id"])
    if len(real_tasks) != 34 or any(task.get("annotations") or task.get("predictions") for task in real_tasks):
        raise WorkflowError("Expected 34 unannotated real pages")
    check_browser_routes(real_tasks, real["id"])

    fixture_project = api.project(SYNTHETIC_TITLE, schema)
    api.ensure_media(fixture_project["id"], "synthetic")
    sha = hashlib.sha256(b"waybill synthetic fixture project").hexdigest()
    key = stable_key(sha, 1)
    png = synthetic_png()
    synthetic = work / "synthetic"
    path = synthetic / f"{key}.png"
    if not path.exists():
        atomic_write(path, png, 0o644)
    elif path.read_bytes() != png:
        raise WorkflowError("Synthetic media was changed")
    task_data = {
        "task_key": key, "source_document_id": "pdf-synthetic-qa", "source_sha256": sha,
        "page_number": 1, "page_count": 1, "image_sha256": hashlib.sha256(png).hexdigest(),
        "image_width": 200, "image_height": 100, "image": f"/data/local-files/?d=synthetic/{key}.png",
        "annotation_schema_version": schema["schema_version"],
    }
    fixture_tasks = api.tasks(fixture_project["id"])
    if not fixture_tasks:
        api.request("POST", f"/api/projects/{fixture_project['id']}/import", [{"data": task_data}])
        fixture_tasks = api.tasks(fixture_project["id"])
    if len(fixture_tasks) != 1 or fixture_tasks[0]["data"] != task_data:
        raise WorkflowError("The synthetic QA project contains unexpected data")
    check_browser_routes(fixture_tasks, fixture_project["id"])
    fixture_task = fixture_tasks[0]
    if not fixture_task.get("annotations"):
        api.request("POST", f"/api/tasks/{fixture_task['id']}/annotations/", {"result": fixture_annotation()})
    raw = api.export_json(fixture_project["id"])
    output = work / "qa" / datetime.now(timezone.utc).strftime("export-%Y%m%d-%H%M%S-%f")
    summary = write_export(output, raw, json.loads(raw), schema, synthetic, media_folder="synthetic")
    if summary["errors"] or summary["exported_pages"] != 1:
        raise WorkflowError(f"Synthetic export validation failed: {summary['issue_codes']}")
    yolo_rows = (output / "yolo" / f"{key}.txt").read_text().splitlines()
    expected = {"2 0.25000000 0.40000000 0.30000000 0.40000000",
                "0 0.70000000 0.80000000 0.20000000 0.20000000"}
    if set(yolo_rows) != expected:
        raise WorkflowError("Synthetic export produced incorrect YOLO classes or geometry")
    fields = [json.loads(row) for row in (output / "fields.jsonl").read_text().splitlines()]
    if {row["state"]: row["transcription"] for row in fields} != {"filled": "SYNTHETIC", "empty": None}:
        raise WorkflowError("Synthetic transcription or empty state was not carried through")
    if any(task.get("annotations") or task.get("predictions") for task in api.tasks(real["id"])):
        raise WorkflowError("The real project was changed during synthetic QA")
    print(json.dumps({"real_project_id": real["id"], "synthetic_project_id": fixture_project["id"],
                      "authenticated_images_verified": len(real_tasks), "real_annotations": 0,
                      "synthetic_export": str(output), "synthetic_yolo_rows": len(yolo_rows), **summary}))


if __name__ == "__main__":
    try:
        main()
    except (WorkflowError, OSError, KeyError, ValueError, TypeError) as error:
        raise SystemExit(str(error) if isinstance(error, WorkflowError) else "Synthetic QA failed")
