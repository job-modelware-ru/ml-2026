from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
import sqlalchemy as sa

from app.api.pipeline import Limit, Offset, SourceView, operator, source_summary
from app.api.summary_engine import Bill, Overview, Vehicle, flag_duplicates, model_names, overview, project, vehicles
from app.config.database import database_engine
from app.db.documents import Missing, one
from app.db.pipeline import runs, sources, validations, waybills


router = APIRouter(prefix="/api", dependencies=[Depends(operator)], tags=["analytics"])


class DocumentSummary(BaseModel):
    source: SourceView
    processing_run_id: UUID | None
    latest_successful_run_id: UUID | None
    historical: bool
    summary: Overview
    grouping_counts: dict[str, int]
    vehicles: list[Vehicle]
    vehicle_models: list[str]
    plates: list[str]
    waybills: list[Bill]


class VehicleList(BaseModel):
    items: list[Vehicle]


class AnalyticsBillList(BaseModel):
    items: list[Bill]
    total: int


def current_runs():
    return (sa.select(runs.c.id, runs.c.source_id).where(runs.c.status == "completed")
            .distinct(runs.c.source_id).order_by(runs.c.source_id, runs.c.created_at.desc(), runs.c.id.desc()).subquery())


def projected(db, run_id=None):
    if run_id is None:
        selected = current_runs()
        base = waybills.join(selected, selected.c.id == waybills.c.run_id)
    else:
        base = waybills
    snapshot = validations.c.snapshot
    query = sa.select(waybills.c.id, waybills.c.source_id, waybills.c.run_id, waybills.c.grouping_status,
                      waybills.c.review_status, snapshot, validations.c.context).select_from(base.join(
        validations, sa.and_(validations.c.waybill_id == waybills.c.id, validations.c.revision == waybills.c.revision)))
    if run_id is not None:
        query = query.where(waybills.c.run_id == run_id)
    return [project(row) for row in db.execute(query.order_by(waybills.c.created_at.desc(), waybills.c.id)).mappings()]


def analytic_session():
    with database_engine().connect().execution_options(isolation_level="REPEATABLE READ") as db:
        with db.begin():
            yield db


Session = Annotated[sa.Connection, Depends(analytic_session)]


class Filters(BaseModel):
    date_from: date | None = None
    date_to: date | None = None
    vehicle_model: Annotated[str | None, Query(max_length=128)] = None
    vehicle_plate: Annotated[str | None, Query(max_length=24)] = None
    source_id: UUID | None = None

    def accepts(self, bill):
        value = bill.fields["doc_date"].value
        day = date.fromisoformat(value) if value is not None else None
        return (not self.source_id or bill.source_id == self.source_id) and (
            not self.date_from or day is not None and day >= self.date_from) and (
            not self.date_to or day is not None and day <= self.date_to) and (
            not self.vehicle_plate or bill.plate == self.vehicle_plate.strip().upper()) and (
            not self.vehicle_model or self.vehicle_model.strip().casefold() in
            (bill.fields["vehicle_model"].value or "").casefold())


def current_bills(db, filters):
    rows = projected(db)
    flag_duplicates(rows)
    return [row for row in rows if filters.accepts(row)]


@router.get("/documents/{id}/summary", response_model=DocumentSummary)
def document_summary(id: UUID, db: Session, run_id: UUID | None = None):
    source = db.execute(source_summary().where(sources.c.id == id)).mappings().one_or_none()
    if source is None:
        raise Missing("record_not_found")
    selected = current_runs()
    latest = db.scalar(sa.select(selected.c.id).where(selected.c.source_id == id))
    if run_id is not None:
        run = one(db, runs, run_id)
        if run["source_id"] != id or run["status"] != "completed":
            raise Missing("record_not_found")
    effective = run_id or latest
    if effective == latest and latest is not None:
        bills = current_bills(db, Filters(source_id=id))
    elif effective is not None:
        bills = projected(db, effective)
        flag_duplicates(bills)
    else:
        bills = []
    grouped = vehicles(bills)
    return DocumentSummary(source=SourceView.model_validate(source), processing_run_id=effective,
                           latest_successful_run_id=latest, historical=effective != latest,
                           summary=overview(bills, 1), grouping_counts={
                               status: sum(b.grouping_status == status for b in bills)
                               for status in ("complete", "incomplete", "ambiguous", "unknown")},
                           vehicles=grouped, vehicle_models=model_names(bills),
                           plates=[v.plate for v in grouped], waybills=bills)


@router.get("/analytics/overview", response_model=Overview)
def fleet_overview(db: Session, filters: Annotated[Filters, Query()]):
    bills = current_bills(db, filters)
    return overview(bills, len({bill.source_id for bill in bills}))


@router.get("/analytics/vehicles", response_model=VehicleList)
def fleet_vehicles(db: Session, filters: Annotated[Filters, Query()]):
    return VehicleList(items=vehicles(current_bills(db, filters)))


@router.get("/analytics/waybills", response_model=AnalyticsBillList)
def analytics_waybills(db: Session, filters: Annotated[Filters, Depends()], limit: Limit = 25, offset: Offset = 0):
    bills = current_bills(db, filters)
    return AnalyticsBillList(items=bills[offset:offset+limit], total=len(bills))
