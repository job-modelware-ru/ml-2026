from uuid import uuid4

import sqlalchemy as sa

from app.db.models import JobStatus
from app.db.pipeline import ingests, jobs, sources
from app.storage import publish_pdf


class Conflict(ValueError):
    pass


class Missing(LookupError):
    pass


def one(db, table, ident, lock=False):
    query = sa.select(table).where(table.c.id == ident)
    if lock:
        query = query.with_for_update()
    row = db.execute(query).mappings().one_or_none()
    if row is None:
        raise Missing("record_not_found")
    return row


def enqueue(db, source, key=None):
    ident = uuid4()
    db.execute(jobs.insert().values(id=ident, source_id=source["id"], document_path=source["storage_key"],
                                   request_key=key, status=JobStatus.PENDING))
    return ident


def register_upload(db, staged, filename, operator, request_key):
    path, key, digest, size, count = staged
    if request_key:
        db.execute(sa.text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 13))"), {"key": request_key})
        prior = db.execute(sa.select(ingests, sources.c.sha256).join(sources).where(
            ingests.c.request_key == request_key)).mappings().one_or_none()
        if prior:
            if prior["sha256"] != digest or prior["operator_id"] != operator:
                raise Conflict("idempotency_key_reused")
            return {"source_document_id": prior["source_id"], "document_job_id": prior["job_id"],
                    "ingest_id": prior["id"], "duplicate": prior["duplicate"]}
    db.execute(sa.text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 31))"), {"key": digest})
    source = db.execute(sa.select(sources).where(sources.c.sha256 == digest)).mappings().one_or_none()
    duplicate = source is not None
    publish_pdf(path, key, digest)
    if source is None:
        source = db.execute(sources.insert().values(id=uuid4(), original_name=filename, storage_key=key,
                                                    sha256=digest, size_bytes=size, page_count=count)
                            .returning(sources)).mappings().one()
    job = db.execute(sa.select(jobs.c.id).where(jobs.c.source_id == source["id"])
                     .order_by(jobs.c.created_at, jobs.c.id).limit(1)).scalar_one_or_none()
    if job is None:
        job = enqueue(db, source)
    ingest = uuid4()
    db.execute(ingests.insert().values(id=ingest, source_id=source["id"], job_id=job, request_key=request_key,
                                     original_name=filename, operator_id=operator, duplicate=duplicate))
    return {"source_document_id": source["id"], "document_job_id": job, "ingest_id": ingest, "duplicate": duplicate}


def reprocess(db, source_id, request_key):
    source = one(db, sources, source_id, lock=True)
    job = db.execute(sa.select(jobs.c.id).where(jobs.c.source_id == source_id,
                                               jobs.c.request_key == request_key)).scalar_one_or_none()
    return job or enqueue(db, source, request_key)
