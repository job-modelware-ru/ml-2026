"""Isolated API integration check. Run with the test DB, token and validation mounts."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import sqlalchemy as sa

from app.config.database import database_engine
from app.db.models import JobStatus
from app.db.pipeline import jobs, pages, runs, sources, validations, waybill_pages, waybills
from app.ml.field_schema import canonical_classes
from app.ml.validation import load_config
from app.worker.validation import build_validated


BASE = os.environ.get("TEST_API", "http://waybill-stage10-api:8000")
TOKEN = Path("/run/test-token").read_text().strip()
METRICS = {}


def request(method, path, body=None, raw=None, headers=None, status=200, auth=True):
    settings = dict(headers or {})
    if auth:
        settings["Authorization"] = "Bearer " + TOKEN
    if body is not None:
        settings["Content-Type"] = "application/json"
        raw = json.dumps(body).encode()
    start = perf_counter()
    req = Request(BASE + path, data=raw, headers=settings, method=method)
    try:
        response = urlopen(req, timeout=30)
    except HTTPError as exc:
        response = exc
    with response:
        data = response.read()
        media = response.headers.get("content-type", "")
        actual = response.code
    if actual != status:
        detail = json.loads(data).get("detail") if "json" in media else None
        code = detail.get("code") if isinstance(detail, dict) else detail
        raise AssertionError(f"{method} returned {actual}, expected {status}: {code}")
    return (json.loads(data) if "json" in media else data), (perf_counter()-start)*1000


def upload(data, key, status=202):
    boundary = "waybill-integration-" + uuid4().hex
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n").encode()
    raw = head + data + f"\r\n--{boundary}--\r\n".encode()
    return request("POST", "/api/documents", raw=raw, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}", "Idempotency-Key": key}, status=status)


def wait_job(job_id, max_wait=180):
    start = perf_counter()
    first_claim = None
    while perf_counter()-start < max_wait:
        value, _ = request("GET", f"/api/jobs/{job_id}")
        if first_claim is None and value["status"] in {"processing", "completed"}:
            first_claim = (perf_counter()-start)*1000
        if value["status"] == "completed":
            return value["result"], first_claim
        if value["status"] == "failed":
            raise AssertionError(f"Job failed with {value['error_details']['code']}")
        sleep(0.5)
    raise TimeoutError("Job did not reach a terminal state")


def operation(revision, **extra):
    return {"operation_id": str(uuid4()), "expected_revision": revision, "reason": "integration fixture", **extra}


def seed_fixture():
    source_id, job_id, run_id, bill_id, page_id = (uuid4() for _ in range(5))
    digest = hashlib.sha256(source_id.bytes).hexdigest()
    source_key = "pdf-" + digest
    page_key = "fixture-page"
    group = {"source_document_id": source_key, "waybill_id": "fixture-waybill", "page_ids": [page_key],
             "grouping_status": "complete", "warnings": []}
    classification = {"source_document_id": source_key, "page_id": page_key, "page_type": "front",
                      "model_version": "fixture"}
    report = {"source_document_id": source_key, "pages": [{"classification": classification,
              "detector_status": "ready", "detections": [], "crops": [], "recognitions": []}],
              "groups": [group], "page_model_status": "ready", "field_model_status": "ready",
              "text_model_status": "ready", "model_version": "fixture", "processing_time_ms": 0}
    config = load_config()
    correlation = build_validated(report, config)["waybills"][0]
    with database_engine().begin() as db:
        db.execute(sources.insert().values(id=source_id, original_name="fixture.pdf", storage_key=f"fixture/{digest}.pdf",
                                           sha256=digest, size_bytes=1, page_count=1))
        db.execute(jobs.insert().values(id=job_id, source_id=source_id, document_path="fixture", status=JobStatus.COMPLETED))
        db.execute(runs.insert().values(id=run_id, source_id=source_id, job_id=job_id, attempt=1, status="completed",
                                        pipeline_version="fixture", recognition=report))
        db.execute(pages.insert().values(id=page_id, run_id=run_id, source_id=source_id, page_index=1,
                                         width=1, height=1, dpi=300, classification=classification))
        db.execute(waybills.insert().values(id=bill_id, run_id=run_id, source_id=source_id,
                                           logical_key=group["waybill_id"], grouping_status="complete"))
        db.execute(waybill_pages.insert().values(waybill_id=bill_id, page_id=page_id, run_id=run_id, position=1))
        db.execute(validations.insert().values(id=uuid4(), waybill_id=bill_id, revision=0, version=config["version"],
                                               context={}, reason="initial_automatic", snapshot=correlation))
    return str(bill_id)


def confirmed_fixture(doc_date, start, end, prior=None):
    bill = seed_fixture()
    values = [doc_date, "Марка", "А123ВС77", start, end, str(end-start), "08:00", "18:00", 600, "Фамилия И. И."]
    assert len(values) == len(canonical_classes()) == 10
    for i, value in enumerate(values):
        body = operation(i, action="add_value", value=value)
        edit, _ = request("PATCH", f"/api/waybills/{bill}/fields/{i}", body)
        assert edit["revision"] == i+1
    context = {"continuity": {"previous_waybill_id": prior, "intermediate_trips_excluded": True,
                             "odometer_replaced": False}} if prior else {}
    confirmed, _ = request("POST", f"/api/waybills/{bill}/confirm", operation(10, **context))
    assert confirmed["review_status"] == "confirmed" and confirmed["confirmation_readiness"]["can_confirm"]
    assert request("GET", f"/api/waybills/{bill}/fields")[0]["candidates"] == []
    return bill, confirmed


def main():
    start = perf_counter()
    while True:
        try:
            request("GET", "/api/health/ready", auth=False)
            break
        except (URLError, AssertionError):
            if perf_counter()-start > 40:
                raise
            sleep(1)
    request("GET", "/api/documents", status=401, auth=False)
    spec, _ = request("GET", "/api/openapi.json", auth=False)
    assert spec["paths"]["/api/documents"]["post"]["security"]
    swagger, _ = request("GET", "/api/docs", auth=False)
    assert b"/api/docs-assets/swagger-ui-bundle.js" in swagger
    payload, _ = request("GET", "/api/docs-assets/swagger-ui-bundle.js", auth=False)
    assert len(payload) > 10**5
    upload(b"not a PDF", "bad-content", 415)
    upload(b"%PDF-1.7\ntruncated", "damaged-pdf", 422)
    upload(b"x"*(4*1024**2+1), "oversize", 413)
    request("GET", f"/api/documents/{uuid4()}", status=404)
    reference = json.loads(Path("/reference/result.json").read_bytes())
    digest = reference["source_document_id"].removeprefix("pdf-")
    file = next(p for p in Path("/pdf").glob("*.pdf") if hashlib.sha256(p.read_bytes()).hexdigest() == digest)
    pdf = file.read_bytes()
    received, METRICS["upload_ms"] = upload(pdf, "validation-pdf")
    repeated, _ = upload(pdf, "validation-pdf")
    other, _ = upload(pdf, "validation-pdf-again")
    assert repeated == received and other["ingest_id"] != received["ingest_id"]
    assert other["document_job_id"] == received["document_job_id"] and other["duplicate"]
    doc, job_id = received["source_document_id"], received["document_job_id"]
    complete, METRICS["queue_wait_observed_ms"] = wait_job(job_id)
    bill, = complete["waybill_ids"]
    doc_list, METRICS["list_ms"] = request("GET", "/api/documents?limit=1&processing_status=completed")
    assert doc_list["items"][0]["id"] == doc
    detail, METRICS["waybill_ms"] = request("GET", f"/api/waybills/{bill}")
    found, _ = request("GET", f"/api/waybills/{bill}/fields")
    first_page = detail["page_ids"][0]
    request("GET", f"/api/pages/{first_page}/image", status=401, auth=False)
    png, _ = request("GET", f"/api/pages/{first_page}/image")
    assert png.startswith(b"\x89PNG")
    image = next(row for row in found["candidates"] if row["crop_sha256"])
    crop, _ = request("GET", f"/api/fields/{image['id']}/crop")
    assert hashlib.sha256(crop).hexdigest() == image["crop_sha256"]
    original, _ = request("GET", f"/api/documents/{doc}/pdf")
    assert hashlib.sha256(original).hexdigest() == digest
    candidate = next(c for c in found["candidates"] if c["class_id"] in {6, 7}
                     and c["prediction"]["normalization"]["normalization_status"] == "normalized")
    field_path = f"/api/waybills/{bill}/fields/{candidate['class_id']}"
    request("PATCH", field_path, operation(0, action="select_candidate", selected_candidate_id=image["id"]),
            status=422) if image["class_id"] != candidate["class_id"] else None
    action = operation(0, action="select_candidate", selected_candidate_id=candidate["id"])
    edited, METRICS["edit_ms"] = request("PATCH", field_path, action)
    assert request("PATCH", field_path, action)[0]["validation_id"] == edited["validation_id"]
    request("PATCH", field_path, operation(0, action="select_candidate", selected_candidate_id=candidate["id"]), status=409)
    reviewed, METRICS["revalidation_ms"] = request("POST", f"/api/waybills/{bill}/validate", operation(1))
    assert next(r for r in reviewed["results"] if r["rule_code"] == "V010")["explanation"] == "exact_pdf_sha256_duplicate"
    hist, _ = request("GET", f"/api/waybills/{bill}/history")
    assert len(hist["events"]) == 2 and len(hist["validations"]) == 3
    request("POST", f"/api/waybills/{bill}/confirm", operation(2), status=409)
    request("POST", f"/api/waybills/{bill}/confirm", operation(0), status=409)
    warm, _ = request("POST", f"/api/documents/{doc}/reprocess", headers={"Idempotency-Key": "repeat-validation"}, status=202)
    warm_result, _ = wait_job(warm["document_job_id"])
    new_bill, = warm_result["waybill_ids"]
    assert new_bill != bill and request("GET", f"/api/waybills/{bill}")[0]["revision"] == 2
    mismatch = f"/api/waybills/{new_bill}/fields/{candidate['class_id']}"
    request("PATCH", mismatch, operation(0, action="select_candidate", selected_candidate_id=candidate["id"]), status=422)
    request("POST", f"/api/waybills/{new_bill}/reconcile", operation(0, previous_waybill_id=bill))
    prior, _ = confirmed_fixture("2024-02-29", 100, 200)
    successor, validation = confirmed_fixture("2024-03-01", 201, 301, prior)
    assert next(r for r in validation["results"] if r["rule_code"] == "V009")["status"] == "warning"
    reopened, _ = request("POST", f"/api/waybills/{successor}/reopen", operation(11))
    assert reopened["review_status"] == "draft"
    document, _ = request("GET", f"/api/documents/{doc}")
    METRICS.update({"pdf_size_bytes": len(pdf), "pages": complete["pages"], "candidates": complete["candidates"],
                    "waybills": len(complete["waybill_ids"]), "runs": [
                        {"duration_ms": run["duration_ms"], **{k: run["details"][k] for k in (
                            "cuda_peak_reserved_bytes", "persistence_ms", "worker_metrics")}}
                        for run in reversed(document["runs"])], "v009": "warning",
                    "v010": "exact_pdf_sha256_duplicate", "confirmed_fixtures": 2,
                    "failed_incomplete_confirmation": True, "test_used_for_inference": False})
    print(json.dumps(METRICS))
    Path("/metrics/stage10-integration.json").write_text(json.dumps(METRICS, indent=2)+"\n")


if __name__ == "__main__":
    main()
