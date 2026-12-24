"""Create the document processing job table."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_document_jobs"
down_revision = None
branch_labels = None
depends_on = None

job_status = postgresql.ENUM(
    "pending", "processing", "completed", "failed",
    name="document_job_status", create_type=False,
)


def upgrade():
    job_status.create(op.get_bind(), checkfirst=False)
    op.create_table(
        "document_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("status", job_status, nullable=False, server_default=sa.text("'pending'")),
        sa.Column("document_path", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("error_details", postgresql.JSONB(none_as_null=True)),
        sa.Column("result", postgresql.JSONB(none_as_null=True)),
        sa.CheckConstraint("attempts >= 0", name="ck_document_jobs_attempts"),
    )
    op.create_index("ix_document_jobs_status_created_at", "document_jobs", ["status", "created_at"])


def downgrade():
    op.drop_table("document_jobs")
    job_status.drop(op.get_bind(), checkfirst=False)
