"""Persistence schema for versioned processing and append-only operator review."""
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from app.db.models import Base


metadata = Base.metadata
uuid = sa.Uuid
jsonb = JSONB(none_as_null=True)


def pk():
    return sa.Column("id", uuid, primary_key=True)


def created():
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


sources = sa.Table(
    "source_documents", metadata, pk(), created(),
    sa.Column("original_name", sa.Text, nullable=False),
    sa.Column("storage_key", sa.Text, nullable=False, unique=True),
    sa.Column("sha256", sa.String(64), nullable=False, unique=True),
    sa.Column("size_bytes", sa.BigInteger, nullable=False),
    sa.Column("mime_type", sa.String(32), nullable=False, server_default="application/pdf"),
    sa.Column("page_count", sa.Integer, nullable=False),
    sa.Column("storage_status", sa.String(16), nullable=False, server_default="available"),
    sa.Column("attributes", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")),
    sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$' AND size_bytes > 0 AND page_count > 0", name="ck_source_integrity"),
    sa.CheckConstraint("storage_status IN ('available', 'missing', 'corrupt')", name="ck_source_storage_status"),
    sa.Index("ix_sources_created", "created_at", "id"),
)

jobs = Base.metadata.tables["document_jobs"]

ingests = sa.Table(
    "source_ingests", metadata, pk(), created(),
    sa.Column("source_id", uuid, sa.ForeignKey(sources.c.id), nullable=False),
    sa.Column("job_id", uuid, nullable=False),
    sa.Column("request_key", sa.String(128), unique=True),
    sa.Column("original_name", sa.Text, nullable=False),
    sa.Column("operator_id", sa.String(128), nullable=False),
    sa.Column("duplicate", sa.Boolean, nullable=False, server_default=sa.false()),
    sa.ForeignKeyConstraint(["job_id", "source_id"], ["document_jobs.id", "document_jobs.source_id"]),
    sa.Index("ix_ingests_source", "source_id", "created_at"),
)

runs = sa.Table(
    "processing_runs", metadata, pk(), created(),
    sa.Column("source_id", uuid, sa.ForeignKey(sources.c.id), nullable=False),
    sa.Column("job_id", uuid, nullable=False),
    sa.Column("attempt", sa.Integer, nullable=False),
    sa.Column("status", sa.String(16), nullable=False),
    sa.Column("pipeline_version", sa.String(32), nullable=False),
    sa.Column("schema_version", sa.String(48)),
    sa.Column("finished_at", sa.DateTime(timezone=True)),
    sa.Column("duration_ms", sa.Float),
    sa.Column("details", jsonb),
    sa.Column("recognition", jsonb),
    sa.ForeignKeyConstraint(["job_id", "source_id"], ["document_jobs.id", "document_jobs.source_id"]),
    sa.UniqueConstraint("job_id", "attempt", name="uq_runs_job_attempt"),
    sa.UniqueConstraint("id", "source_id", name="uq_runs_source_identity"),
    sa.CheckConstraint("status IN ('processing', 'completed', 'failed') AND attempt > 0", name="ck_run_status"),
    sa.Index("ix_runs_source_created", "source_id", "created_at"),
)

pages = sa.Table(
    "document_pages", metadata, pk(),
    sa.Column("run_id", uuid, nullable=False),
    sa.Column("source_id", uuid, nullable=False),
    sa.Column("page_index", sa.Integer, nullable=False),
    sa.Column("storage_key", sa.Text),
    sa.Column("sha256", sa.String(64)),
    sa.Column("width", sa.Integer, nullable=False),
    sa.Column("height", sa.Integer, nullable=False),
    sa.Column("dpi", sa.Integer, nullable=False),
    sa.Column("classification", jsonb, nullable=False),
    sa.ForeignKeyConstraint(["run_id", "source_id"], ["processing_runs.id", "processing_runs.source_id"]),
    sa.UniqueConstraint("run_id", "page_index", name="uq_pages_run_number"),
    sa.UniqueConstraint("id", "run_id", name="uq_pages_run_identity"),
    sa.CheckConstraint("page_index > 0 AND width > 0 AND height > 0 AND dpi > 0"
                       " AND (storage_key IS NULL) = (sha256 IS NULL)", name="ck_page_geometry"),
)

waybills = sa.Table(
    "waybills", metadata, pk(), created(),
    sa.Column("run_id", uuid, nullable=False),
    sa.Column("source_id", uuid, nullable=False),
    sa.Column("logical_key", sa.Text, nullable=False),
    sa.Column("grouping_status", sa.String(16), nullable=False),
    sa.Column("review_status", sa.String(16), nullable=False, server_default="draft"),
    sa.Column("revision", sa.Integer, nullable=False, server_default="0"),
    sa.Column("requires_manual_review", sa.Boolean, nullable=False, server_default=sa.true()),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    sa.Column("confirmed_at", sa.DateTime(timezone=True)),
    sa.Column("confirmed_by", sa.String(128)),
    sa.Column("confirmed_revision", sa.Integer),
    sa.Column("doc_date", sa.Date),
    sa.Column("vehicle_plate", sa.Text),
    sa.Column("has_errors", sa.Boolean, nullable=False, server_default=sa.false()),
    sa.ForeignKeyConstraint(["run_id", "source_id"], ["processing_runs.id", "processing_runs.source_id"]),
    sa.UniqueConstraint("run_id", "logical_key", name="uq_waybill_logical_run"),
    sa.UniqueConstraint("id", "run_id", name="uq_waybill_run_identity"),
    sa.CheckConstraint("review_status IN ('draft', 'confirmed') AND revision >= 0", name="ck_waybill_review"),
    sa.CheckConstraint("(review_status = 'confirmed' AND confirmed_at IS NOT NULL AND confirmed_by IS NOT NULL"
                       " AND confirmed_revision IS NOT NULL AND confirmed_revision = revision)"
                       " OR (review_status = 'draft' AND confirmed_at IS NULL AND confirmed_by IS NULL"
                       " AND confirmed_revision IS NULL)", name="ck_waybill_confirmation"),
    sa.CheckConstraint("grouping_status IN ('complete', 'incomplete', 'ambiguous', 'unknown')", name="ck_waybill_grouping"),
    sa.Index("ix_waybill_source_created", "source_id", "created_at"),
    sa.Index("ix_waybill_plate_date", "vehicle_plate", "doc_date"),
    sa.Index("ix_waybill_review_created", "review_status", "created_at"),
)

waybill_pages = sa.Table(
    "waybill_pages", metadata,
    sa.Column("waybill_id", uuid, primary_key=True),
    sa.Column("page_id", uuid, primary_key=True),
    sa.Column("run_id", uuid, nullable=False),
    sa.Column("position", sa.Integer, nullable=False),
    sa.ForeignKeyConstraint(["waybill_id", "run_id"], ["waybills.id", "waybills.run_id"]),
    sa.ForeignKeyConstraint(["page_id", "run_id"], ["document_pages.id", "document_pages.run_id"]),
    sa.UniqueConstraint("run_id", "page_id", name="uq_waybill_page_membership"),
    sa.UniqueConstraint("waybill_id", "position", name="uq_waybill_page_position"),
    sa.UniqueConstraint("waybill_id", "page_id", "run_id", name="uq_waybill_page_run_identity"),
    sa.CheckConstraint("position > 0", name="ck_waybill_page_position"),
)

candidates = sa.Table(
    "extracted_fields", metadata, pk(),
    sa.Column("run_id", uuid, nullable=False),
    sa.Column("waybill_id", uuid, nullable=False),
    sa.Column("page_id", uuid, nullable=False),
    sa.Column("class_id", sa.SmallInteger, nullable=False),
    sa.Column("detection_id", sa.Text, nullable=False),
    sa.Column("recognition_id", sa.Text, nullable=False),
    sa.Column("normalization_id", sa.Text, nullable=False),
    sa.Column("crop_key", sa.Text),
    sa.Column("crop_sha256", sa.String(64)),
    sa.Column("prediction", jsonb, nullable=False),
    sa.ForeignKeyConstraint(["waybill_id", "page_id", "run_id"],
                            ["waybill_pages.waybill_id", "waybill_pages.page_id", "waybill_pages.run_id"]),
    sa.UniqueConstraint("run_id", "detection_id", name="uq_candidate_detection"),
    sa.UniqueConstraint("run_id", "recognition_id", name="uq_candidate_recognition"),
    sa.UniqueConstraint("run_id", "normalization_id", name="uq_candidate_normalization"),
    sa.UniqueConstraint("waybill_id", "class_id", "id", name="uq_candidate_field_identity"),
    sa.CheckConstraint("class_id BETWEEN 0 AND 9 AND (crop_key IS NULL) = (crop_sha256 IS NULL)",
                       name="ck_candidate_metadata"),
)

events = sa.Table(
    "review_events", metadata, pk(), created(),
    sa.Column("waybill_id", uuid, sa.ForeignKey(waybills.c.id), nullable=False),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.Column("kind", sa.String(16), nullable=False),
    sa.Column("operator_id", sa.String(128), nullable=False),
    sa.Column("class_id", sa.SmallInteger),
    sa.Column("candidate_id", uuid),
    sa.Column("request_hash", sa.String(64), nullable=False),
    sa.Column("payload", jsonb, nullable=False),
    sa.ForeignKeyConstraint(["waybill_id", "class_id", "candidate_id"],
                            ["extracted_fields.waybill_id", "extracted_fields.class_id", "extracted_fields.id"]),
    sa.UniqueConstraint("waybill_id", "revision", name="uq_review_revision"),
    sa.CheckConstraint("kind IN ('correction','validate','confirm','reopen','reconcile') AND revision > 0", name="ck_review_kind"),
)

confirmed = sa.Table(
    "confirmed_fields", metadata,
    sa.Column("waybill_id", uuid, sa.ForeignKey(waybills.c.id), primary_key=True),
    sa.Column("class_id", sa.SmallInteger, primary_key=True),
    sa.Column("candidate_id", uuid),
    sa.Column("event_id", uuid, sa.ForeignKey(events.c.id), nullable=False),
    sa.Column("confirmation_status", sa.String(24), nullable=False),
    sa.Column("value", jsonb),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.ForeignKeyConstraint(["waybill_id", "class_id", "candidate_id"],
                            ["extracted_fields.waybill_id", "extracted_fields.class_id", "extracted_fields.id"]),
    sa.CheckConstraint("class_id BETWEEN 0 AND 9 AND ((confirmation_status = 'confirmed' AND value IS NOT NULL)"
                       " OR (confirmation_status = 'confirmed_empty' AND value IS NULL))", name="ck_confirmed_value"),
)

validations = sa.Table(
    "validation_runs", metadata, pk(), created(),
    sa.Column("waybill_id", uuid, sa.ForeignKey(waybills.c.id), nullable=False),
    sa.Column("event_id", uuid, sa.ForeignKey(events.c.id)),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.Column("version", sa.String(32), nullable=False),
    sa.Column("reason", sa.String(48), nullable=False),
    sa.Column("context", jsonb, nullable=False),
    sa.Column("snapshot", jsonb, nullable=False),
    sa.UniqueConstraint("waybill_id", "revision", name="uq_validation_revision"),
    sa.CheckConstraint("revision >= 0 AND jsonb_typeof(snapshot -> 'validation_results') = 'array'"
                       " AND jsonb_array_length(snapshot -> 'validation_results') = 12", name="ck_validation_rules"),
)
