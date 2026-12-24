from datetime import date, datetime
from hmac import compare_digest
import os
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile
from fastapi import Path as PathParameter
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr
import sqlalchemy as sa

from app.config.database import database_engine
from app.db.documents import Conflict, Missing, one, register_upload, reprocess
from app.db.pipeline import candidates, confirmed, events, ingests, jobs, pages, runs, sources, validations, waybill_pages, waybills
from app.db.review import edit, latest, present
from app.ml.exceptions import PreparationError
from app.storage import checked_file, limits, safe_name, staged_pdf
from app.ml.validation import load_config


security = HTTPBearer(auto_error=False)


def operator(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)]):
    try:
        token = Path(os.environ.get("WAYBILL_OPERATOR_TOKEN_FILE", "/run/secrets/waybill_operator_token")).read_bytes().strip()
    except OSError:
        raise HTTPException(503, detail={"code": "operator_auth_unconfigured"}) from None
    if len(token) < 32 or credentials is None or not compare_digest(token, credentials.credentials.encode()):
        raise HTTPException(401, detail={"code": "operator_auth_required"},
                            headers={"WWW-Authenticate": "Bearer"})
    actor = os.environ.get("WAYBILL_OPERATOR_ID", "local-operator")
    if not actor.strip() or len(actor) > 128:
        raise HTTPException(503, detail={"code": "operator_auth_unconfigured"})
    return actor


Operator = Annotated[str, Depends(operator)]
Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[!-~]+$")]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]


class Failure(BaseModel):
    detail: dict


router = APIRouter(prefix="/api", dependencies=[Depends(operator)], responses={
    401: {"model": Failure}, 404: {"model": Failure}, 409: {"model": Failure},
    422: {"model": Failure}, 503: {"model": Failure},
})


class UploadResult(BaseModel):
    source_document_id: UUID
    document_job_id: UUID
    ingest_id: UUID
    duplicate: bool


class JobResult(BaseModel):
    document_job_id: UUID


class SourceView(BaseModel):
    id: UUID
    original_name: str
    sha256: str
    size_bytes: int
    mime_type: str
    page_count: int
    storage_status: str
    created_at: datetime
    processing_status: str | None = None
    waybill_count: int = 0
    run_count: int = 0
    import_count: int = 0


class JobView(BaseModel):
    id: UUID
    source_id: UUID | None
    status: str
    attempts: int
    created_at: datetime
    updated_at: datetime
    claimed_at: datetime | None
    error_details: dict | None
    result: dict | None


class RunView(BaseModel):
    id: UUID
    job_id: UUID
    status: str
    attempt: int
    pipeline_version: str
    schema_version: str | None
    duration_ms: float | None
    created_at: datetime
    finished_at: datetime | None
    details: dict | None


class DocumentView(SourceView):
    jobs: list[JobView]
    runs: list[RunView]


class PageView(BaseModel):
    id: UUID
    run_id: UUID
    source_id: UUID
    page_index: int
    width: int
    height: int
    dpi: int
    sha256: str | None
    classification: dict


class WaybillView(BaseModel):
    id: UUID
    run_id: UUID
    source_id: UUID
    grouping_status: str
    review_status: str
    revision: int
    requires_manual_review: bool
    has_errors: bool
    doc_date: date | None
    vehicle_plate: str | None
    confirmed_at: datetime | None
    confirmed_by: str | None
    confirmed_revision: int | None
    updated_at: datetime
    confirmed_values: dict[str, int | str] = Field(default_factory=dict)
    error_count: int = 0
    warning_count: int = 0


class WaybillDetail(WaybillView):
    page_ids: list[UUID]
    confirmation_readiness: dict


class DocumentList(BaseModel):
    items: list[SourceView]
    offset: int
    limit: int


class WaybillList(BaseModel):
    items: list[WaybillView]
    offset: int
    limit: int


class CandidateView(BaseModel):
    id: UUID
    page_id: UUID
    class_id: int
    crop_sha256: str | None
    prediction: dict


class FieldView(BaseModel):
    candidates: list[CandidateView]
    field_review: dict
    fields: dict


class ValidationView(BaseModel):
    validation_id: UUID
    waybill_id: UUID
    revision: int
    review_status: str
    version: str
    reason: str
    confirmation_readiness: dict
    field_review: dict
    results: list[dict]


class HistoryView(BaseModel):
    events: list[dict]
    validations: list[dict]
    offset: int
    limit: int


class Continuity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    previous_waybill_id: UUID
    intermediate_trips_excluded: bool = Field(strict=True)
    odometer_replaced: bool = Field(strict=True)


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {"operation_id": "00000000-0000-0000-0000-000000000001",
                    "expected_revision": 0, "reason": "fixture review"}
    })
    operation_id: UUID
    expected_revision: StrictInt = Field(ge=0)
    reason: str = Field(min_length=1, max_length=512, pattern=r"\S")
    confirmed_return_day_offset: StrictInt | None = Field(default=None, ge=0, le=366)
    continuity: Continuity | None = None
    acknowledge_warnings: list[str] = Field(default_factory=list, max_length=12)


class CorrectionRequest(ReviewRequest):
    action: Literal["select_candidate", "correct_value", "add_value", "confirm_unchanged", "confirm_empty"]
    value: StrictInt | StrictStr | None = None
    selected_candidate_id: UUID | None = None


class ReconcileRequest(ReviewRequest):
    previous_waybill_id: UUID


class Dashboard(BaseModel):
    documents: int
    waybills: int
    jobs: dict[str, int]
    reviews: dict[str, int]


class SystemView(BaseModel):
    database_revision: str
    max_pdf_bytes: int
    max_pdf_pages: int
    validation_version: str
    validation_rules: dict
    model_versions: list[dict]


@router.get("/dashboard", response_model=Dashboard)
def dashboard():
    with database_engine().connect() as db:
        counts = db.execute(sa.select(
            sa.select(sa.func.count()).select_from(sources).scalar_subquery().label("documents"),
            sa.select(sa.func.count()).select_from(waybills).scalar_subquery().label("waybills"),
        )).mappings().one()
        job_counts = dict(db.execute(sa.select(jobs.c.status, sa.func.count()).group_by(jobs.c.status)).all())
        review_counts = dict(db.execute(sa.select(waybills.c.review_status, sa.func.count())
                                       .group_by(waybills.c.review_status)).all())
        return {**counts, "jobs": {s: job_counts.get(s, 0) for s in ("pending", "processing", "completed", "failed")},
                "reviews": {s: review_counts.get(s, 0) for s in ("draft", "confirmed")}}


@router.get("/system", response_model=SystemView)
def system_details():
    config = load_config()
    pdf_limits = limits()
    with database_engine().connect() as db:
        revision = db.execute(sa.text("select version_num from alembic_version")).scalar_one()
        model_versions = db.scalar(sa.select(runs.c.details["model_versions"]).where(runs.c.status == "completed")
                                   .order_by(runs.c.finished_at.desc()).limit(1))
    return {"database_revision": revision, "max_pdf_bytes": pdf_limits.max_file_bytes,
            "max_pdf_pages": pdf_limits.max_pages, "validation_version": config["version"],
            "validation_rules": config["rules"], "model_versions": model_versions or []}


@router.post("/documents", response_model=UploadResult, status_code=202,
             responses={413: {"model": Failure}, 415: {"model": Failure}, 507: {"model": Failure}})
def upload(file: Annotated[UploadFile, File()], actor: Operator, request_key: Key):
    """Validate a bounded PDF, store it by SHA-256, and return a PostgreSQL job."""
    try:
        filename = safe_name(file.filename)
        with staged_pdf(file.file) as staged, database_engine().begin() as db:
            return register_upload(db, staged, filename, actor, request_key)
    except PreparationError as exc:
        status = {"file_size_limit": 413, "storage_space_limit": 507, "not_pdf": 415}.get(exc.code, 422)
        raise HTTPException(status, detail={"code": exc.code}) from None


def conditions(source_column, doc_date, vehicle_plate, review_status, has_errors, processing_status):
    filters = [(waybills.c.doc_date, doc_date), (waybills.c.vehicle_plate, vehicle_plate),
               (waybills.c.review_status, review_status), (waybills.c.has_errors, has_errors)]
    required = [col == value for col, value in filters if value is not None]
    where = []
    if required:
        where.append(sa.exists(sa.select(1).select_from(waybills).where(waybills.c.source_id == source_column, *required)
                               .correlate(sources)) if source_column is sources.c.id else sa.and_(*required))
    if processing_status is not None:
        if source_column is sources.c.id:
            last_status = (sa.select(jobs.c.status).where(jobs.c.source_id == source_column)
                           .order_by(jobs.c.created_at.desc(), jobs.c.id.desc()).limit(1).scalar_subquery())
        else:
            last_status = (sa.select(jobs.c.status).join(runs, runs.c.job_id == jobs.c.id)
                           .where(runs.c.id == waybills.c.run_id).scalar_subquery())
        where.append(last_status == processing_status)
    return where


Processing = Literal["pending", "processing", "completed", "failed"]
Review = Literal["draft", "confirmed"]
Ordering = Literal["newest", "oldest"]


def listing(table, filters, limit, offset, order, uploaded_after=None, uploaded_before=None):
    order_by = (table.c.created_at, table.c.id)
    date_column = sources.c.created_at
    query = source_summary() if table is sources else sa.select(table)
    if table is waybills and (uploaded_after or uploaded_before):
        query = query.join(sources, sources.c.id == table.c.source_id)
    if uploaded_after:
        filters.append(date_column >= uploaded_after)
    if uploaded_before:
        filters.append(date_column < uploaded_before)
    with database_engine().connect() as db:
        rows = db.execute(query.where(*filters)
                          .order_by(*(k.desc() if order == "newest" else k.asc() for k in order_by))
                          .offset(offset).limit(limit)).mappings().all()
        if table is waybills:
            rows = with_waybill_stats(db, rows)
        return {"items": rows, "limit": limit, "offset": offset}


def source_summary():
    def count_rows(table, label):
        return (sa.select(sa.func.count()).select_from(table).where(table.c.source_id == sources.c.id)
                .correlate(sources).scalar_subquery().label(label))
    status = (sa.select(jobs.c.status).where(jobs.c.source_id == sources.c.id).correlate(sources)
              .order_by(jobs.c.created_at.desc(), jobs.c.id.desc()).limit(1).scalar_subquery())
    return sa.select(sources, status.label("processing_status"), count_rows(waybills, "waybill_count"),
                     count_rows(runs, "run_count"), count_rows(ingests, "import_count"))


def with_waybill_stats(db, rows):
    if not rows:
        return []
    ids = [row["id"] for row in rows]
    projections = {id: {} for id in ids}
    for id, class_id, value in db.execute(sa.select(confirmed.c.waybill_id, confirmed.c.class_id, confirmed.c.value)
                                          .where(confirmed.c.waybill_id.in_(ids), confirmed.c.value.is_not(None))):
        projections[id][str(class_id)] = value
    snapshots = dict(db.execute(sa.select(validations.c.waybill_id, validations.c.snapshot["validation_results"])
                                .join(waybills, sa.and_(waybills.c.id == validations.c.waybill_id,
                                                       waybills.c.revision == validations.c.revision))
                                .where(validations.c.waybill_id.in_(ids))).all())
    return [{**row, "confirmed_values": projections[row["id"]],
             "error_count": sum(r["status"] == "failed" and r["severity"] == "error"
                                for r in snapshots.get(row["id"], ())),
             "warning_count": sum(r["status"] == "warning" for r in snapshots.get(row["id"], ()))}
            for row in rows]


@router.get("/documents", response_model=DocumentList)
def documents(limit: Limit = 25, offset: Offset = 0, order: Ordering = "newest",
              doc_date: date | None = None, vehicle_plate: str | None = None, review_status: Review | None = None,
              has_errors: bool | None = None, processing_status: Processing | None = None,
              uploaded_after: datetime | None = None, uploaded_before: datetime | None = None):
    """Page through sources. Business filters refer to operator-confirmed fields."""
    return listing(sources, conditions(sources.c.id, doc_date, vehicle_plate, review_status, has_errors,
                                       processing_status), limit, offset, order, uploaded_after, uploaded_before)


@router.get("/documents/{id}", response_model=DocumentView)
def document(id: UUID):
    with database_engine().connect() as db:
        source = db.execute(source_summary().where(sources.c.id == id)).mappings().one_or_none()
        if source is None:
            raise Missing("record_not_found")
        return {**source,
                "jobs": db.execute(sa.select(jobs).where(jobs.c.source_id == id).order_by(
                    jobs.c.created_at.desc()).limit(100)).mappings().all(),
                "runs": db.execute(sa.select(runs).where(runs.c.source_id == id).order_by(
                    runs.c.created_at.desc()).limit(100)).mappings().all()}


@router.post("/documents/{id}/reprocess", response_model=JobResult, status_code=202)
def reprocess_document(id: UUID, request_key: Key):
    """Queue an independent ML run; existing waybills and confirmations are preserved."""
    with database_engine().begin() as db:
        return {"document_job_id": reprocess(db, id, request_key)}


@router.get("/jobs/{id}", response_model=JobView)
def job(id: UUID):
    with database_engine().connect() as db:
        return one(db, jobs, id)


@router.get("/documents/{id}/pages", response_model=list[PageView])
def document_pages(id: UUID, run_id: UUID | None = None):
    with database_engine().connect() as db:
        one(db, sources, id)
        if run_id is None:
            run_id = db.execute(sa.select(runs.c.id).where(runs.c.source_id == id, runs.c.status == "completed")
                                .order_by(runs.c.created_at.desc(), runs.c.id.desc()).limit(1)).scalar_one_or_none()
        elif one(db, runs, run_id)["source_id"] != id:
            raise Missing("record_not_found")
        return db.execute(sa.select(pages).where(pages.c.source_id == id, pages.c.run_id == run_id)
                          .order_by(pages.c.page_index)).mappings().all()


@router.get("/waybills", response_model=WaybillList)
def waybill_list(limit: Limit = 25, offset: Offset = 0, order: Ordering = "newest",
                 doc_date: date | None = None, vehicle_plate: str | None = None, review_status: Review | None = None,
                 has_errors: bool | None = None, processing_status: Processing | None = None,
                 uploaded_after: datetime | None = None, uploaded_before: datetime | None = None,
                 source_id: UUID | None = None, run_id: UUID | None = None):
    filters = conditions(waybills.c.source_id, doc_date, vehicle_plate, review_status, has_errors, processing_status)
    if source_id is not None:
        filters.append(waybills.c.source_id == source_id)
    if run_id is not None:
        filters.append(waybills.c.run_id == run_id)
    return listing(waybills, filters, limit, offset, order, uploaded_after, uploaded_before)


@router.get("/waybills/{id}", response_model=WaybillDetail)
def waybill(id: UUID):
    with database_engine().connect() as db:
        row = one(db, waybills, id)
        ids = db.execute(sa.select(waybill_pages.c.page_id).where(waybill_pages.c.waybill_id == id)
                         .order_by(waybill_pages.c.position)).scalars().all()
        return {**with_waybill_stats(db, [row])[0], "page_ids": ids,
                "confirmation_readiness": latest(db, id)["snapshot"]["confirmation_readiness"]}


@router.get("/waybills/{id}/fields", response_model=FieldView)
def fields(id: UUID):
    with database_engine().connect() as db:
        one(db, waybills, id)
        snapshot = latest(db, id)["snapshot"]
        rows = db.execute(sa.select(candidates).where(candidates.c.waybill_id == id)
                          .order_by(candidates.c.class_id, candidates.c.detection_id)).mappings().all()
        return {"candidates": rows, "fields": snapshot["fields"], "field_review": snapshot["field_review"]}


@router.get("/waybills/{id}/validation", response_model=ValidationView)
def validation(id: UUID, revision: Annotated[int | None, Query(ge=0)] = None):
    with database_engine().connect() as db:
        row = one(db, waybills, id)
        if revision is None:
            return present(latest(db, id), row["review_status"])
        snapshot = db.execute(sa.select(validations).where(validations.c.waybill_id == id,
                                                          validations.c.revision == revision)).mappings().one_or_none()
        if snapshot is None:
            raise Missing("validation_not_found")
        status = one(db, events, snapshot["event_id"])["payload"]["review_status"] if snapshot["event_id"] else "draft"
        return present(snapshot, status)


@router.get("/waybills/{id}/history", response_model=HistoryView)
def history(id: UUID, limit: Limit = 25, offset: Offset = 0):
    with database_engine().connect() as db:
        one(db, waybills, id)
        event_rows = db.execute(sa.select(events).where(events.c.waybill_id == id).order_by(events.c.revision)
                                .limit(limit).offset(offset)).mappings().all()
        run_rows = db.execute(sa.select(validations.c.id, validations.c.revision, validations.c.created_at,
                                        validations.c.reason, validations.c.version)
                              .where(validations.c.waybill_id == id).order_by(validations.c.revision)
                              .limit(limit).offset(offset)).mappings().all()
        return {"events": [dict(row) for row in event_rows], "validations": [dict(row) for row in run_rows],
                "limit": limit, "offset": offset}


def mutation(id, actor, kind, body, **extra):
    try:
        with database_engine().begin() as db:
            return edit(db, id, actor, kind, {**body.model_dump(mode="json"), **extra})
    except (ValueError, KeyError) as exc:
        if isinstance(exc, Conflict):
            raise
        raise HTTPException(422, detail={"code": "invalid_review_input"}) from None


@router.patch("/waybills/{id}/fields/{class_id}", response_model=ValidationView)
def patch_field(id: UUID, class_id: Annotated[int, PathParameter(ge=0, le=9)], body: CorrectionRequest, actor: Operator):
    """Apply one operator action with optimistic version checking, then revalidate on CPU."""
    return mutation(id, actor, "correction", body, class_id=class_id)


@router.post("/waybills/{id}/validate", response_model=ValidationView)
def revalidate(id: UUID, body: ReviewRequest, actor: Operator):
    return mutation(id, actor, "validate", body)


@router.post("/waybills/{id}/confirm", response_model=ValidationView)
def confirm(id: UUID, body: ReviewRequest, actor: Operator):
    """Confirm only the current revision when all ten required values and rules permit."""
    return mutation(id, actor, "confirm", body)


@router.post("/waybills/{id}/reopen", response_model=ValidationView)
def reopen(id: UUID, body: ReviewRequest, actor: Operator):
    return mutation(id, actor, "reopen", body)


@router.post("/waybills/{id}/reconcile", response_model=ValidationView)
def reconcile(id: UUID, body: ReconcileRequest, actor: Operator):
    """Record an explicit comparison with a prior run without transferring confirmations."""
    return mutation(id, actor, "reconcile", body)


def file_response(table, id, path_column, digest_column, mime):
    with database_engine().connect() as db:
        row = one(db, table, id)
    if not row[path_column]:
        raise Missing("artifact_not_found")
    path = checked_file(row[path_column], row[digest_column])
    return FileResponse(path, media_type=mime, headers={"Cache-Control": "private, no-store",
                                                        "X-Content-Type-Options": "nosniff",
                                                        "Content-Disposition": "attachment" if mime == "application/pdf" else "inline"})


@router.get("/documents/{id}/pdf", response_class=FileResponse)
def pdf(id: UUID):
    return file_response(sources, id, "storage_key", "sha256", "application/pdf")


@router.get("/pages/{id}/image", response_class=FileResponse)
def image(id: UUID):
    return file_response(pages, id, "storage_key", "sha256", "image/png")


@router.get("/fields/{id}/crop", response_class=FileResponse)
def crop(id: UUID):
    return file_response(candidates, id, "crop_key", "crop_sha256", "image/png")
