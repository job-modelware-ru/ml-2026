from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class JobStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Base(DeclarativeBase):
    pass


class DocumentJob(Base):
    __tablename__ = "document_jobs"
    __table_args__ = (
        sa.CheckConstraint("attempts >= 0", name="ck_document_jobs_attempts"),
        sa.Index("ix_document_jobs_status_created_at", "status", "created_at"),
        sa.UniqueConstraint("id", "source_id", name="uq_jobs_source_identity"),
        sa.UniqueConstraint("source_id", "request_key", name="uq_jobs_reprocess_key"),
        sa.Index("ix_document_jobs_lease", "status", "heartbeat_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    status: Mapped[JobStatus] = mapped_column(
        sa.Enum(
            JobStatus,
            name="document_job_status",
            values_callable=lambda statuses: [status.value for status in statuses],
        ),
        server_default=sa.text("'pending'"),
    )
    document_path: Mapped[str] = mapped_column(sa.Text)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), onupdate=sa.func.now()
    )
    attempts: Mapped[int] = mapped_column(server_default=sa.text("0"))
    error_details: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    result: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    source_id: Mapped[UUID | None] = mapped_column(sa.ForeignKey("source_documents.id", name="fk_jobs_source"))
    request_key: Mapped[str | None] = mapped_column(sa.String(128))
    lease_id: Mapped[UUID | None]
    claimed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
