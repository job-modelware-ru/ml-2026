"""Benchmark and verify stage 12 isolated application state and its file backup."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import tarfile
from uuid import uuid4

import sqlalchemy as sa

from app.config.database import database_engine
from app.db.pipeline import candidates, events, jobs, pages, runs, sources, validations, waybills
from app.storage import checked_file, safe_path


OUT = Path("/metrics")


def benchmark():
    from stage10 import request, upload, wait_job

    pdf = (OUT / "validation-input.pdf").read_bytes()
    receipt, upload_ms = upload(pdf, uuid4().hex)
    assert receipt["duplicate"]
    source = receipt["source_document_id"]
    first = receipt["document_job_id"]
    requested, _ = request("POST", f"/api/documents/{source}/reprocess",
                           headers={"Idempotency-Key": uuid4().hex}, status=202)
    job = requested["document_job_id"]
    warm, queue_ms = wait_job(job, max_wait=260)
    assert warm["pages"] == 2 and warm["candidates"] == 19
    assert len(warm["waybill_ids"]) == 1
    card, card_ms = request("GET", f"/api/waybills/{warm['waybill_ids'][0]}")
    assert card["review_status"] == "draft"
    actual = {}
    with database_engine().connect() as db:
        records = db.execute(sa.select(runs.c.details, jobs.c.created_at, jobs.c.claimed_at, jobs.c.id)
                             .join(jobs, runs.c.job_id == jobs.c.id).where(jobs.c.id.in_([first, job]),
                                                                         runs.c.status == "completed"))
        for details, created, claimed, job_id in records:
            worker = details["worker_metrics"]
            actual["cold" if str(job_id) == first else "warm"] = {
                "worker_ms": worker["elapsed_ms"], "worker_cold": worker["cold"],
                "queue_ms": (claimed-created).total_seconds()*1000,
                "persistence_ms": details["persistence_ms"], "peak_reserved_bytes": details["cuda_peak_reserved_bytes"],
                "pages": details["pages"], "candidates": details["candidates"],
            }
    assert actual["cold"]["worker_cold"] and not actual["warm"]["worker_cold"]
    result = {"duplicate_upload_http_ms": upload_ms, "warm_queue_observed_ms": queue_ms,
              "card_http_ms": card_ms, **actual}
    (OUT / "backend-timing.json").write_text(json.dumps(result, indent=2))
    print("Cold and warm Validation runs, deduplication and PostgreSQL persistence verified")


def inventory():
    def checks():
        return [(sources.c.storage_key, sources.c.sha256), (pages.c.storage_key, pages.c.sha256),
                (candidates.c.crop_key, candidates.c.crop_sha256)]

    with database_engine().connect() as db:
        files = {}
        for key_column, digest_column in checks():
            for key, digest in db.execute(sa.select(key_column, digest_column).where(key_column.is_not(None))):
                assert digest and files.setdefault(key, digest) == digest
        tables = {t.name: db.scalar(sa.select(sa.func.count()).select_from(t))
                  for t in (sources, jobs, runs, pages, candidates, waybills, events, validations)}
    return {"files": files, "tables": tables}


def backup_files():
    catalog = inventory()
    with tarfile.open(OUT / "documents.tar", "x") as archive:
        for key, digest in sorted(catalog["files"].items()):
            path = checked_file(key, digest)
            archive.add(path, arcname=key, recursive=False)
    (OUT / "backup-inventory.json").write_text(json.dumps(catalog, indent=2))
    print(f"Backed up {len(catalog['files'])} PostgreSQL-linked files")


def restore_files():
    expected = json.loads((OUT / "backup-inventory.json").read_bytes())
    restored = inventory()
    assert expected == restored
    with tarfile.open(OUT / "documents.tar") as archive:
        members = archive.getmembers()
        assert {member.name for member in members} == restored["files"].keys()
        assert len(members) == len(restored["files"])
        for member in members:
            assert member.isfile()
            path = safe_path(member.name)
            with archive.extractfile(member) as stream:
                data = stream.read()
            assert sha256(data).hexdigest() == restored["files"][member.name]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as target:
                target.write(data)
            checked_file(member.name, restored["files"][member.name])
    result = {"restored_files": len(restored["files"]), "tables": restored["tables"], "sha256_verified": True}
    (OUT / "restore-result.json").write_text(json.dumps(result, indent=2))
    print(f"Restored PostgreSQL inventory and verified {result['restored_files']} related files")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "backup", "restore"))
    mode = parser.parse_args().mode
    expected_db = "stage12_restore" if mode == "restore" else "stage12_acceptance"
    if os.environ.get("POSTGRES_DB") != expected_db:
        raise RuntimeError("Stage 12 isolated fixture DB required")
    {"benchmark": benchmark, "backup": backup_files, "restore": restore_files}[mode]()


if __name__ == "__main__":
    main()
