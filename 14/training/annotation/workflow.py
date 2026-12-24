from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from xml.etree import ElementTree as ET


PROJECT_TITLE = "Waybill Analyzer — Field Annotation"
SYNTHETIC_TITLE = "Waybill Analyzer — Synthetic QA"
LABEL_STUDIO_URL = "http://127.0.0.1:8080"
SCHEMA_PATH = Path("/schema/classes.v1.json")
TEMPLATE_PATH = Path(__file__).with_name("label_config.xml")
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
COLORS = ("#006b65", "#2452a0", "#6f3a95", "#a05a20", "#8d303e",
          "#36742d", "#8a471c", "#385574", "#69468c", "#be7043")


class WorkflowError(Exception):
    """Emit only messages which are safe for console logs."""


def load_schema(path=SCHEMA_PATH):
    schema = json.loads(path.read_text(encoding="utf-8"))
    classes = schema["classes"]
    if schema["schema_version"] != 1 or [item["id"] for item in classes] != list(range(10)):
        raise WorkflowError("Unexpected YOLO schema version or IDs")
    if len({item["name"] for item in classes}) != len(classes):
        raise WorkflowError("YOLO class names must be distinct")
    return schema


def label_config(schema):
    root = ET.parse(TEMPLATE_PATH).getroot()
    labels = root.find("RectangleLabels")
    for item in schema["classes"]:
        ET.SubElement(labels, "Label", value=item["name"], background=COLORS[item["id"]])
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Studio:
    def __init__(self, token):
        if not token:
            raise WorkflowError("Local API token is missing")
        self.token = token
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, method, path, payload=None, *, raw=False):
        if not path.startswith("/api/"):
            raise WorkflowError("Expected a local API path")
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(LABEL_STUDIO_URL + path, data=body, method=method, headers={
            "Authorization": f"Token {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        try:
            with self.opener.open(request, timeout=30) as reply:
                content = reply.read()
        except HTTPError as exc:
            raise WorkflowError(f"Label Studio API {method} {path.split('?')[0]} returned HTTP {exc.code}") from None
        except (URLError, TimeoutError):
            raise WorkflowError("Label Studio API could not be reached") from None
        return content if raw else json.loads(content) if content else None

    def pages(self, path, key, **params):
        page, count = 1, 0
        seen = set()
        while True:
            result = self.request("GET", path + "?" + urlencode({**params, "page": page, "page_size": 100}))
            items = result if isinstance(result, list) else result.get(key, result.get("results", []))
            if not isinstance(items, list):
                raise WorkflowError("Unexpected pagination response")
            for item in items:
                if item["id"] in seen:
                    raise WorkflowError("Label Studio pagination returned duplicate IDs")
                seen.add(item["id"])
                count += 1
                yield item
            if isinstance(result, list):
                if len(items) < 100:
                    return
            elif "next" in result and not result["next"]:
                return
            elif count >= result.get("total", result.get("count", count)):
                return
            if not items:
                raise WorkflowError("Label Studio pagination ended prematurely")
            page += 1

    def project(self, title, schema=None):
        matching = [item for item in self.pages("/api/projects/", "results") if item["title"] == title]
        if len(matching) > 1:
            raise WorkflowError("More than one Label Studio project has the requested title")
        if not matching:
            if schema is None:
                raise WorkflowError("The Label Studio project does not exist")
            return self.request("POST", "/api/projects/", {
                "title": title,
                "description": "Original PNG pages. Tasks with empty annotations are awaiting manual review.",
                "label_config": label_config(schema),
                "maximum_annotations": 1,
                "enable_empty_annotation": False,
            })
        project = self.request("GET", f"/api/projects/{matching[0]['id']}/")
        if schema is not None:
            current = ET.canonicalize(project["label_config"], strip_text=True)
            desired = ET.canonicalize(label_config(schema), strip_text=True)
            if current != desired:
                raise WorkflowError("Existing project has a different labeling config")
        return project

    def tasks(self, project_id):
        return list(self.pages("/api/tasks/", "tasks", project=project_id, fields="all", resolve_uri="false"))

    def ensure_media(self, project_id, folder):
        if folder not in ("originals", "synthetic"):
            raise WorkflowError("Unexpected local media folder")
        path = f"/waybill-media/{folder}"
        endpoint = "/api/storages/localfiles/"
        storages = self.request("GET", endpoint + "?" + urlencode({"project": project_id}))
        matching = [item for item in storages if item["path"] == path]
        if len(matching) > 1:
            raise WorkflowError("Duplicate local media storage")
        if not matching:
            self.request("POST", endpoint, {
                "project": project_id, "path": path, "title": f"Waybill {folder}",
                "recursive_scan": False, "regex_filter": r"^[0-9a-f]{64}\.png$",
                "synchronizable": False, "use_blob_urls": True,
            })

    def export_json(self, project_id):
        return self.request(
            "GET", f"/api/projects/{project_id}/export?exportType=JSON&download_all_tasks=true", raw=True
        )


def image_size(data):
    if data[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" or len(data) < 24:
        raise WorkflowError("Expected an original PNG")
    return struct.unpack(">II", data[16:24])


def stable_key(sha, number, namespace=""):
    return hashlib.sha256(f"{namespace}{sha}:{number}".encode()).hexdigest()


def task_data(row, version):
    sha, number = row["source_sha256"], row["page_number"]
    image_sha = row["original_image_sha256"]
    if not HEX_DIGEST.fullmatch(sha) or not HEX_DIGEST.fullmatch(image_sha):
        raise WorkflowError("Manifest contains an invalid hash")
    if type(number) is not int or type(row["page_count"]) is not int or not 1 <= number <= row["page_count"]:
        raise WorkflowError("Manifest contains an invalid page number")
    key = stable_key(sha, number)
    return {
        "task_key": key, "source_document_id": row["source_document_id"], "source_sha256": sha,
        "page_number": number, "page_count": row["page_count"], "image_sha256": image_sha,
        "image_width": row["width"], "image_height": row["height"],
        "image": f"/data/local-files/?d=originals/{key}.png", "annotation_schema_version": version,
    }


def atomic_write(path, data, mode=0o600):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            temp.chmod(mode)
            handle.write(data)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@contextmanager
def import_lock(work):
    with (work / ".annotation-import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def stage_pages(source, originals, schema):
    source = source.resolve()
    rows = (source / "manifest.jsonl").read_bytes()
    report = json.loads((source / "processing_report.json").read_bytes())
    if report["manifest_sha256"] != hashlib.sha256(rows).hexdigest():
        raise WorkflowError("Processed manifest and report do not match")
    tasks = {}
    for line in rows.splitlines():
        row = json.loads(line)
        data = task_data(row, schema["schema_version"])
        path = (source / row["original_image_path"]).resolve()
        if not path.is_relative_to(source):
            raise WorkflowError("Original PNG path escapes the dataset")
        content = path.read_bytes()
        if (hashlib.sha256(content).hexdigest() != data["image_sha256"]
                or image_size(content) != (data["image_width"], data["image_height"])):
            raise WorkflowError("Original PNG does not match manifest hash or dimensions")
        key = data["task_key"]
        if key in tasks:
            raise WorkflowError("Processed manifest contains a duplicate page")
        target = originals / f"{key}.png"
        if target.is_symlink() or (target.exists() and target.read_bytes() != content):
            raise WorkflowError("Existing media differs from manifest; import stopped to preserve annotations")
        if not target.exists():
            atomic_write(target, content, 0o644)
        tasks[key] = data
    if not tasks:
        raise WorkflowError("There are no pages to import")
    return tasks


def import_pages(api, source, work, schema):
    with import_lock(work):
        originals = work / "originals"
        project = api.project(PROJECT_TITLE, schema)
        requested = stage_pages(source, originals, schema)
        api.ensure_media(project["id"], "originals")
        existing = {}
        for task in api.tasks(project["id"]):
            data = task["data"]
            key = data.get("task_key")
            if not key or key in existing:
                raise WorkflowError("Project contains an unmanaged or duplicate task")
            if key in requested and requested[key] != data:
                raise WorkflowError("Existing task differs from the original page metadata")
            existing[key] = data
        missing = [{"data": data} for key, data in requested.items() if key not in existing]
        if missing:
            api.request("POST", f"/api/projects/{project['id']}/import", missing)
        live_keys = [task["data"].get("task_key") for task in api.tasks(project["id"])]
        if len(set(live_keys)) != len(live_keys) or not requested.keys() <= set(live_keys):
            raise WorkflowError("Post-import verification failed")
        return {"project_id": project["id"], "source_pages": len(requested), "created": len(missing),
                "reused": len(requested) - len(missing), "project_tasks": len(live_keys)}
