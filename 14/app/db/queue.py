from datetime import timedelta
from uuid import uuid4

import sqlalchemy as sa

from app.db.models import JobStatus
from app.db.pipeline import jobs, runs, sources


PIPELINE_VERSION = "waybill-pipeline-v1"
MAX_ATTEMPTS = 3
LEASE = timedelta(seconds=90)


class LeaseLost(RuntimeError):
    pass


def advisory(db, job_id, release=False):
    fn = sa.func.pg_advisory_unlock if release else sa.func.pg_try_advisory_lock
    key = sa.func.hashtextextended(str(job_id), 43)
    return db.execute(sa.select(fn(key))).scalar_one()


def claim(db):
    cutoff = sa.func.now() - LEASE
    eligible = sa.or_(jobs.c.status == JobStatus.PENDING,
                      sa.and_(jobs.c.status == JobStatus.PROCESSING, jobs.c.heartbeat_at < cutoff))
    pending = db.execute(sa.select(jobs).where(jobs.c.source_id.is_not(None), eligible)
                         .order_by(jobs.c.created_at, jobs.c.id).limit(16)
                         .with_for_update(skip_locked=True)).mappings().all()
    for row in pending:
        job_id = row["id"]
        if not advisory(db, job_id):
            continue
        if row["lease_id"]:
            db.execute(runs.update().where(runs.c.id == row["lease_id"], runs.c.status == "processing")
                       .values(status="failed", finished_at=sa.func.now(), details={"code": "lease_expired"}))
        if row["attempts"] >= MAX_ATTEMPTS:
            db.execute(jobs.update().where(jobs.c.id == job_id).values(
                status=JobStatus.FAILED, lease_id=None, updated_at=sa.func.now(), error_details={"code": "retry_limit"}))
            advisory(db, job_id, release=True)
            continue
        token = uuid4()
        attempt = row["attempts"] + 1
        db.execute(jobs.update().where(jobs.c.id == job_id).values(
            status=JobStatus.PROCESSING, attempts=attempt, lease_id=token, claimed_at=sa.func.now(),
            heartbeat_at=sa.func.now(), updated_at=sa.func.now()))
        db.execute(runs.insert().values(id=token, source_id=row["source_id"], job_id=job_id, attempt=attempt,
                                       status="processing", pipeline_version=PIPELINE_VERSION))
        source = db.execute(sa.select(sources).where(sources.c.id == row["source_id"])).mappings().one()
        return job_id, token, attempt, source
    return None


def lease_filter(job_id, token):
    return sa.and_(jobs.c.id == job_id, jobs.c.lease_id == token, jobs.c.status == JobStatus.PROCESSING)


def heartbeat(db, job_id, token):
    return db.execute(jobs.update().where(lease_filter(job_id, token))
                      .values(heartbeat_at=sa.func.now())).rowcount == 1


def verify_lease(db, job_id, token):
    if db.execute(sa.select(jobs.c.id).where(lease_filter(job_id, token)).with_for_update()
                  ).scalar_one_or_none() is None:
        raise LeaseLost()


def fail(db, job_id, token, attempt, code, retryable=False):
    verify_lease(db, job_id, token)
    retry = retryable and attempt < MAX_ATTEMPTS
    evidence = {"code": code, "retryable": retryable, "attempt": attempt}
    db.execute(runs.update().where(runs.c.id == token).values(
        status="failed", details=evidence, finished_at=sa.func.now()))
    db.execute(jobs.update().where(jobs.c.id == job_id).values(
        status=JobStatus.PENDING if retry else JobStatus.FAILED, lease_id=None,
        error_details=evidence, updated_at=sa.func.now()))
