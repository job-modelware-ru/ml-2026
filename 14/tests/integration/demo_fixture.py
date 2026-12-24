"""Prepare an explicitly fictional demonstration record in a dedicated database."""

import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import pymupdf as fitz
import sqlalchemy as sa

from app.config.database import database_engine
from app.db.pipeline import sources
from app.storage import safe_path
from stage10 import operation, request, wait_job
from stage11_fixture import VALUES, fixture


OUTPUT = Path("/demo")
MARKER = OUTPUT / "manifest.json"


def main():
    if os.environ.get("POSTGRES_DB") != "waybill_demo":
        raise RuntimeError("Dedicated demonstration database required")
    if MARKER.exists():
        manifest = json.loads(MARKER.read_bytes())
        verify(manifest)
        return
    with database_engine().connect() as db:
        if db.execute(sa.select(sa.func.count()).select_from(sources)).scalar_one():
            raise RuntimeError("An existing demonstration database requires its original manifest")

    bill = fixture()
    for index, value in enumerate(VALUES):
        body = operation(index, action="add_value", value=value, reason="Fictional demonstration data")
        request("PATCH", f"/api/waybills/{bill}/fields/{index}", body)
    record, _ = request("GET", f"/api/waybills/{bill}")
    source_id = record["source_id"]
    # The fixture values are explicitly entered through the review API.
    request("POST", f"/api/waybills/{bill}/confirm",
            operation(record["revision"], reason="Fictional demonstration data"))

    with database_engine().connect() as db:
        storage_key = db.execute(sa.select(sources.c.storage_key).where(sources.c.id == UUID(source_id))).scalar_one()
    # Reuse the harmless UI fixture, rasterized into a different PDF for actual inference.
    scan = OUTPUT / "demo-scan.pdf"
    with fitz.open(safe_path(storage_key)) as original, fitz.open() as raster:
        for page in original:
            target = raster.new_page(width=page.rect.width, height=page.rect.height)
            target.insert_image(target.rect, pixmap=page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5)))
        raster.save(scan)
    boundary = uuid4().hex
    raw = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="demo-scan.pdf"\r\n'
           "Content-Type: application/pdf\r\n\r\n").encode() + scan.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    receipt, _ = request("POST", "/api/documents", raw=raw, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}", "Idempotency-Key": uuid4().hex,
    }, status=202)
    # Persist the identifiers before waiting so a timed-out inference can be resumed.
    manifest = {"fixture_bill": bill, "fixture_source": source_id,
                "scan_source": receipt["source_document_id"], "scan_job": receipt["document_job_id"]}
    MARKER.write_text(json.dumps(manifest), encoding="utf-8")
    verify(manifest)


def verify(manifest):
    wait_job(manifest["scan_job"], max_wait=300)
    fixture_report, _ = request("GET", f"/api/documents/{manifest['fixture_source']}/summary")
    scan_report, _ = request("GET", f"/api/documents/{manifest['scan_source']}/summary")
    assert fixture_report["summary"]["completeness"]["known"] == 10
    assert fixture_report["summary"]["metrics"]["reported_distance_km"]["value"] == "25"
    assert scan_report["summary"]["completeness"]["confirmed"] == 0
    assert scan_report["source"]["page_count"] == 2
    request("GET", "/api/analytics/overview", auth=False, status=401)
    print("Fictional summary and genuine scan inference verified")
    print(f"Fixture: /documents/{manifest['fixture_source']}/summary")
    print(f"Scan: /documents/{manifest['scan_source']}/summary")
    print("Scan known fields:", scan_report["summary"]["completeness"]["known"])


if __name__ == "__main__":
    main()
