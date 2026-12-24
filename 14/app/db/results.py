import json
from pathlib import PurePosixPath
from time import perf_counter
from uuid import uuid4

import sqlalchemy as sa

from app.db.models import JobStatus
from app.db.pipeline import candidates, ingests, jobs, pages, runs, validations, waybill_pages, waybills
from app.db.queue import verify_lease
from app.storage import safe_path, sha256


def artifact(prefix, relative):
    child = PurePosixPath(relative)
    if child.is_absolute() or ".." in child.parts or "\\" in relative:
        raise ValueError("invalid_processing_artifact")
    key = f"{prefix}/{child}"
    return key, sha256(safe_path(key))


def inventory(prefix, report, validated):
    """Hash artifacts before opening the database transaction."""
    page_rows = {}
    for item in report["pages"]:
        tag = item["classification"]
        key, digest = artifact(prefix, item["image"]) if item["image"] else (None, None)
        page_rows[tag["page_id"]] = dict(id=uuid4(), page_index=tag["page_index"], storage_key=key,
                                         sha256=digest, width=item["width"], height=item["height"],
                                         dpi=item["dpi"], classification=tag)
    candidate_files = {}
    for bill in validated["waybills"]:
        for rows in bill["field_candidates"].values():
            for row in rows:
                crop = row["crop"]
                candidate_files[row["candidate_id"]] = artifact(prefix, crop["image"]) if crop else (None, None)
    return page_rows, candidate_files


def ingest_context(db, source_id, source_key):
    imports = db.execute(sa.select(ingests.c.id).where(ingests.c.source_id == source_id)
                         .order_by(ingests.c.created_at.desc(), ingests.c.id.desc()).limit(101)).scalars().all()
    if not imports:
        return {}
    return {"source_ingest_id": str(imports[0]), "previous_documents": [
        {"source_ingest_id": str(i), "source_document_id": source_key} for i in imports[1:]
    ]}


def complete(db, job_id, token, source, report, validated, records, initial_context=None):
    started = perf_counter()
    verify_lease(db, job_id, token)
    if report["source_document_id"] != "pdf-" + source["sha256"] or len(report["pages"]) != source["page_count"]:
        raise ValueError("source_integrity_mismatch")
    page_rows, candidate_files = records
    for row in page_rows.values():
        db.execute(pages.insert().values(**row, run_id=token, source_id=source["id"]))
    ids = []
    for bill in validated["waybills"]:
        bill_id = uuid4()
        ids.append(str(bill_id))
        db.execute(waybills.insert().values(id=bill_id, run_id=token, source_id=source["id"],
                                           logical_key=bill["waybill_id"], grouping_status=bill["grouping_status"],
                                           has_errors=any(r["status"] == "failed" and r["severity"] == "error"
                                                          for r in bill["validation_results"])))
        for n, key in enumerate(bill["page_ids"], 1):
            db.execute(waybill_pages.insert().values(waybill_id=bill_id, page_id=page_rows[key]["id"],
                                                      run_id=token, position=n))
        rows = []
        for group in bill["field_candidates"].values():
            for row in group:
                norm = row["normalization"]
                key, checksum = candidate_files[row["candidate_id"]]
                rows.append(dict(id=uuid4(), run_id=token, waybill_id=bill_id, page_id=page_rows[row["page_id"]]["id"],
                                 class_id=norm["class_id"], detection_id=row["candidate_id"],
                                 recognition_id=norm["recognition_id"], normalization_id=norm["normalization_id"],
                                 crop_key=key, crop_sha256=checksum, prediction=row))
        if rows:
            db.execute(candidates.insert(), rows)
        db.execute(validations.insert().values(id=uuid4(), waybill_id=bill_id, revision=0,
                                               version=validated["validation_run"]["configuration_version"],
                                               context=initial_context or {}, reason="initial_automatic", snapshot=bill))
    summary = {"processing_run_id": str(token), "waybill_ids": ids, "pages": len(page_rows),
               "candidates": len(candidate_files), "persistence_ms": (perf_counter()-started)*1000}
    details = {"configuration": report["configuration"], "padding": report["padding"],
               "model_versions": [bill["model_versions"] for bill in validated["waybills"]],
               "cuda_peak_reserved_bytes": report["cuda_peak_reserved_bytes"],
               "cuda_peak_allocated_bytes": report["cuda_peak_allocated_bytes"],
               "worker_metrics": report.get("worker_metrics", {}), **summary}
    details["initial_validation_run"] = validated["validation_run"]
    db.execute(runs.update().where(runs.c.id == token).values(
        status="completed", finished_at=sa.func.now(), schema_version=validated["schema_version"],
        duration_ms=report["processing_time_ms"], details=details, recognition=json.loads(json.dumps(report, allow_nan=False))))
    db.execute(jobs.update().where(jobs.c.id == job_id).values(status=JobStatus.COMPLETED, lease_id=None,
                                                               error_details=None, result=summary, updated_at=sa.func.now()))
    return summary
