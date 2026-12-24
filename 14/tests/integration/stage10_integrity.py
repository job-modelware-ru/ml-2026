"""Verify concurrency and ownership after the isolated Stage 10 API scenario."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.config.database import database_engine
from app.db.pipeline import candidates, pages, runs, waybill_pages, waybills
from stage10 import confirmed_fixture, operation, request, seed_fixture, upload
from hashlib import sha256
import json
from pathlib import Path


def main():
    listing, _ = request("GET", "/api/waybills?processing_status=completed&limit=10")
    assert listing["items"]
    bill = seed_fixture()
    barrier = Barrier(2)

    def contend(_):
        body = operation(0, action="add_value", value="Fixture")
        barrier.wait()
        try:
            request("PATCH", f"/api/waybills/{bill}/fields/1", body)
            return "ok"
        except AssertionError as exc:
            if "returned 409" not in str(exc):
                raise
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(contend, range(2))) == ["conflict", "ok"]
    history, _ = request("GET", f"/api/waybills/{bill}/history")
    assert len(history["events"]) == 1
    initial, _ = request("GET", f"/api/waybills/{bill}/validation?revision=0")
    assert initial["revision"] == 0
    with database_engine().connect() as db:
        d = db.execute(sa.select(candidates).limit(1)).mappings().one()
        page = db.execute(sa.select(pages).where(pages.c.run_id != d["run_id"]).limit(1)).mappings().one()
        target = db.execute(sa.select(waybills).where(waybills.c.id == d["waybill_id"])).mappings().one()
    try:
        with database_engine().begin() as db:
            db.execute(waybill_pages.insert().values(waybill_id=target["id"], page_id=page["id"],
                                                     run_id=target["run_id"], position=99))
    except IntegrityError:
        pass
    else:
        raise AssertionError("Cross-run page membership allowed")
    for statement in (
        candidates.update().where(candidates.c.id == d["id"]).values(crop_key="changed"),
        runs.update().where(runs.c.id == d["run_id"]).values(recognition=None),
    ):
        try:
            with database_engine().begin() as db:
                db.execute(statement)
        except DBAPIError as exc:
            assert "immutable stage 10" in str(exc.orig)
        else:
            raise AssertionError("Original inference is mutable")
    request("PATCH", f"/api/waybills/{bill}/fields/1",
            {**operation(1, action="correct_value", value="Next"), "operator_id": "untrusted"},
            status=422)
    _, duplicate = confirmed_fixture("2024-02-29", 100, 200)
    assert next(r for r in duplicate["results"] if r["rule_code"] == "V010")["explanation"] == "potential_logical_duplicate"
    original = json.loads(Path("/reference/result.json").read_bytes())["source_document_id"][4:]
    pdf = next(p.read_bytes() for p in Path("/pdf").glob("*.pdf") if sha256(p.read_bytes()).hexdigest() == original)
    recorded, _ = upload(pdf, "validation-pdf")
    assert not recorded["duplicate"] and upload(pdf, "validation-pdf")[0] == recorded
    print("Concurrent edits, cross-run foreign key, immutable predictions, operator spoof rejection, "
          "logical duplicate and exact idempotent response passed")


if __name__ == "__main__":
    main()
