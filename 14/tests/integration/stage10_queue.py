"""Queue and DB fault checks. Use only a designated isolated fixture database."""
import os
from unittest.mock import Mock
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.config.database import database_engine
from app.db.documents import enqueue
from app.db.pipeline import jobs, runs, sources
from app.db.queue import LeaseLost, advisory, claim, verify_lease
from app.worker.queue_service import JobFailure, process


def main():
    if os.environ.get("POSTGRES_DB") not in {"clean_stage10", "stage12_faults"}:
        raise RuntimeError("Run lease checks only on isolated fixture database")
    engine = database_engine()
    with engine.begin() as db:
        source = db.execute(sources.insert().values(id=uuid4(), original_name="fixture.pdf", storage_key="fixture.pdf",
                                                   sha256="a"*64, size_bytes=1, page_count=1)
                            .returning(sources)).mappings().one()
        job_id = enqueue(db, source)
    with engine.connect() as owner, engine.connect() as other:
        with owner.begin():
            old_claim = claim(owner)
        with other.begin():
            assert claim(other) is None
            other.execute(jobs.update().where(jobs.c.id == job_id).values(
                heartbeat_at=sa.func.now()-sa.text("INTERVAL '120 seconds'")))
            assert claim(other) is None
        # Closing the lock connection simulates loss of a stopped Worker session.
        owner.invalidate()
        with other.begin():
            fresh = claim(other)
            assert fresh[0] == job_id and fresh[1] != old_claim[1] and fresh[2] == 2
            assert other.execute(sa.select(runs.c.status).where(runs.c.id == old_claim[1])).scalar_one() == "failed"
            try:
                verify_lease(other, job_id, old_claim[1])
            except LeaseLost:
                pass
            else:
                raise AssertionError("Expired attempt can still persist")
        for attempt in (2, 3):
            process(engine, Mock(run=Mock(side_effect=JobFailure("cuda_oom", retryable=True))), fresh)
            with other.begin():
                advisory(other, job_id, release=True)
                state = other.execute(sa.select(jobs).where(jobs.c.id == job_id)).mappings().one()
                assert state["attempts"] == attempt
                assert state["status"] == ("pending" if attempt == 2 else "failed")
                if attempt == 2:
                    fresh = claim(other)
                else:
                    assert claim(other) is None
    with engine.begin() as db:
        other_job = enqueue(db, source)
    with engine.connect() as conn:
        with conn.begin():
            attempt = claim(conn)
            assert attempt[0] == other_job
        process(engine, Mock(run=Mock(side_effect=OSError("test disk write failure"))), attempt)
        with conn.begin():
            advisory(conn, other_job, release=True)
            failed = conn.execute(sa.select(jobs.c.error_details).where(jobs.c.id == other_job)).scalar_one()
            assert failed["code"] == "storage_error"
    try:
        with engine.begin() as db:
            db.execute(sources.insert().values(id=uuid4(), original_name="duplicate.pdf", storage_key="different.pdf",
                                               sha256="a"*64, size_bytes=1, page_count=1))
    except IntegrityError:
        pass
    else:
        raise AssertionError("SHA-256 uniqueness absent")
    disconnected = sa.create_engine(engine.url.set(port=1), connect_args={"connect_timeout": 2})
    try:
        with disconnected.connect():
            raise AssertionError("Unexpected isolated DB connection")
    except SQLAlchemyError:
        pass
    finally:
        disconnected.dispose()
    with engine.connect() as db:
        assert db.execute(sa.select(sa.literal(1))).scalar_one() == 1
    print("Queue fencing, expired lease, bounded GPU retry, disk write error, uniqueness and DB reconnection passed")


if __name__ == "__main__":
    main()
