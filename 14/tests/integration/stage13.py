"""Check stage 13 reporting across duplicate imports and successive GPU runs."""
import json
import os
from pathlib import Path
from uuid import uuid4

from stage10 import request, upload, wait_job


ROOT = Path("/metrics")


def main():
    if os.environ.get("POSTGRES_DB") != "stage13_acceptance":
        raise RuntimeError("Stage 13 isolated environment required")
    fixture = json.loads((ROOT / "fixture.json").read_bytes())["bill_id"]
    review, _ = request("GET", f"/api/waybills/{fixture}/history")
    assert any(event["kind"] == "confirm" for event in review["events"])

    pdf = (ROOT / "validation-input.pdf").read_bytes()
    receipt, _ = upload(pdf, uuid4().hex)
    repeated, _ = upload(pdf, uuid4().hex)
    assert receipt["duplicate"] and repeated["duplicate"]
    assert repeated["document_job_id"] == receipt["document_job_id"]
    assert repeated["source_document_id"] == receipt["source_document_id"]
    source = repeated["source_document_id"]
    route = f"/api/documents/{source}/summary"
    request("GET", route, status=401, auth=False)
    initial, _ = request("GET", route)
    assert initial["source"]["import_count"] >= 3
    assert initial["summary"]["waybills"] == 1
    assert initial["summary"]["completeness"]["known"] < 10
    assert initial["summary"]["status"] in {"partial", "unresolved"}
    before, _ = request("GET", f"/api/analytics/overview?source_id={source}")
    assert before["documents"] == before["waybills"] == 1

    job, _ = request("POST", f"/api/documents/{source}/reprocess", status=202,
                     headers={"Idempotency-Key": uuid4().hex})
    result, _ = wait_job(job["document_job_id"], max_wait=240)
    assert result["pages"] == 2 and result["candidates"] == 19
    latest, _ = request("GET", route)
    assert latest["processing_run_id"] == result["processing_run_id"] != initial["processing_run_id"]
    assert latest["source"]["run_count"] == 2
    old, _ = request("GET", route + "?run_id=" + initial["processing_run_id"])
    assert old["historical"]
    assert old["waybills"] == initial["waybills"]
    assert latest["summary"]["completeness"]["confirmed"] == 0
    assert all(bill["review_status"] == "draft" for bill in latest["waybills"])
    after, _ = request("GET", f"/api/analytics/overview?source_id={source}")
    assert after["documents"] == after["waybills"] == 1
    bills, _ = request("GET", f"/api/analytics/waybills?source_id={source}&limit=1")
    assert bills["total"] == len(bills["items"]) == 1
    wrong_period, _ = request("GET", f"/api/analytics/waybills?source_id={source}&date_from=2100-01-01")
    assert wrong_period["total"] == 0
    history, _ = request("GET", f"/api/waybills/{fixture}/history")
    assert history == review
    print("Exact reimports, latest successful run, immutable historical review, no fake confirmation and filtered totals passed")


if __name__ == "__main__":
    main()
