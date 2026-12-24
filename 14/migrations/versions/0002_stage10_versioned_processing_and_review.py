"""versioned processing and review

Revision ID: 0002_stage10
Revises: 0001_document_jobs
Create Date: 2026-12-02 17:26:43.799869
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0002_stage10'
down_revision = '0001_document_jobs'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('source_documents',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('original_name', sa.Text(), nullable=False),
    sa.Column('storage_key', sa.Text(), nullable=False),
    sa.Column('sha256', sa.String(length=64), nullable=False),
    sa.Column('size_bytes', sa.BigInteger(), nullable=False),
    sa.Column('mime_type', sa.String(length=32), server_default='application/pdf', nullable=False),
    sa.Column('page_count', sa.Integer(), nullable=False),
    sa.Column('storage_status', sa.String(length=16), server_default='available', nullable=False),
    sa.Column('attributes', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$' AND size_bytes > 0 AND page_count > 0", name='ck_source_integrity'),
    sa.CheckConstraint("storage_status IN ('available', 'missing', 'corrupt')", name='ck_source_storage_status'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('sha256'),
    sa.UniqueConstraint('storage_key')
    )
    op.create_index('ix_sources_created', 'source_documents', ['created_at', 'id'], unique=False)
    op.add_column('document_jobs', sa.Column('source_id', sa.Uuid(), nullable=True))
    op.add_column('document_jobs', sa.Column('request_key', sa.String(length=128), nullable=True))
    op.add_column('document_jobs', sa.Column('lease_id', sa.Uuid(), nullable=True))
    op.add_column('document_jobs', sa.Column('claimed_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('document_jobs', sa.Column('heartbeat_at', sa.DateTime(timezone=True), nullable=True))
    op.create_index('ix_document_jobs_lease', 'document_jobs', ['status', 'heartbeat_at'], unique=False)
    op.create_unique_constraint('uq_jobs_reprocess_key', 'document_jobs', ['source_id', 'request_key'])
    op.create_unique_constraint('uq_jobs_source_identity', 'document_jobs', ['id', 'source_id'])
    op.create_foreign_key('fk_jobs_source', 'document_jobs', 'source_documents', ['source_id'], ['id'])
    op.create_table('processing_runs',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('source_id', sa.Uuid(), nullable=False),
    sa.Column('job_id', sa.Uuid(), nullable=False),
    sa.Column('attempt', sa.Integer(), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('pipeline_version', sa.String(length=32), nullable=False),
    sa.Column('schema_version', sa.String(length=48), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('duration_ms', sa.Float(), nullable=True),
    sa.Column('details', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=True),
    sa.Column('recognition', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=True),
    sa.CheckConstraint("status IN ('processing', 'completed', 'failed') AND attempt > 0", name='ck_run_status'),
    sa.ForeignKeyConstraint(['job_id', 'source_id'], ['document_jobs.id', 'document_jobs.source_id'], ),
    sa.ForeignKeyConstraint(['source_id'], ['source_documents.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('id', 'source_id', name='uq_runs_source_identity'),
    sa.UniqueConstraint('job_id', 'attempt', name='uq_runs_job_attempt')
    )
    op.create_index('ix_runs_source_created', 'processing_runs', ['source_id', 'created_at'], unique=False)
    op.create_table('source_ingests',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('source_id', sa.Uuid(), nullable=False),
    sa.Column('job_id', sa.Uuid(), nullable=False),
    sa.Column('request_key', sa.String(length=128), nullable=True),
    sa.Column('original_name', sa.Text(), nullable=False),
    sa.Column('operator_id', sa.String(length=128), nullable=False),
    sa.ForeignKeyConstraint(['job_id', 'source_id'], ['document_jobs.id', 'document_jobs.source_id'], ),
    sa.ForeignKeyConstraint(['source_id'], ['source_documents.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('request_key')
    )
    op.create_index('ix_ingests_source', 'source_ingests', ['source_id', 'created_at'], unique=False)
    op.create_table('document_pages',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('run_id', sa.Uuid(), nullable=False),
    sa.Column('source_id', sa.Uuid(), nullable=False),
    sa.Column('page_index', sa.Integer(), nullable=False),
    sa.Column('storage_key', sa.Text(), nullable=True),
    sa.Column('sha256', sa.String(length=64), nullable=True),
    sa.Column('width', sa.Integer(), nullable=False),
    sa.Column('height', sa.Integer(), nullable=False),
    sa.Column('dpi', sa.Integer(), nullable=False),
    sa.Column('classification', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=False),
    sa.CheckConstraint('page_index > 0 AND width > 0 AND height > 0 AND dpi > 0 AND (storage_key IS NULL) = (sha256 IS NULL)', name='ck_page_geometry'),
    sa.ForeignKeyConstraint(['run_id', 'source_id'], ['processing_runs.id', 'processing_runs.source_id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('id', 'run_id', name='uq_pages_run_identity'),
    sa.UniqueConstraint('run_id', 'page_index', name='uq_pages_run_number')
    )
    op.create_table('waybills',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('run_id', sa.Uuid(), nullable=False),
    sa.Column('source_id', sa.Uuid(), nullable=False),
    sa.Column('logical_key', sa.Text(), nullable=False),
    sa.Column('grouping_status', sa.String(length=16), nullable=False),
    sa.Column('review_status', sa.String(length=16), server_default='draft', nullable=False),
    sa.Column('revision', sa.Integer(), server_default='0', nullable=False),
    sa.Column('requires_manual_review', sa.Boolean(), server_default=sa.text('true'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('confirmed_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('confirmed_by', sa.String(length=128), nullable=True),
    sa.Column('confirmed_revision', sa.Integer(), nullable=True),
    sa.Column('doc_date', sa.Date(), nullable=True),
    sa.Column('vehicle_plate', sa.Text(), nullable=True),
    sa.Column('has_errors', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.CheckConstraint("grouping_status IN ('complete', 'incomplete', 'ambiguous', 'unknown')", name='ck_waybill_grouping'),
    sa.CheckConstraint("review_status IN ('draft', 'confirmed') AND revision >= 0", name='ck_waybill_review'),
    sa.ForeignKeyConstraint(['run_id', 'source_id'], ['processing_runs.id', 'processing_runs.source_id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('id', 'run_id', name='uq_waybill_run_identity'),
    sa.UniqueConstraint('run_id', 'logical_key', name='uq_waybill_logical_run')
    )
    op.create_index('ix_waybill_plate_date', 'waybills', ['vehicle_plate', 'doc_date'], unique=False)
    op.create_index('ix_waybill_review_created', 'waybills', ['review_status', 'created_at'], unique=False)
    op.create_index('ix_waybill_source_created', 'waybills', ['source_id', 'created_at'], unique=False)
    op.create_table('waybill_pages',
    sa.Column('waybill_id', sa.Uuid(), nullable=False),
    sa.Column('page_id', sa.Uuid(), nullable=False),
    sa.Column('run_id', sa.Uuid(), nullable=False),
    sa.Column('position', sa.Integer(), nullable=False),
    sa.CheckConstraint('position > 0', name='ck_waybill_page_position'),
    sa.ForeignKeyConstraint(['page_id', 'run_id'], ['document_pages.id', 'document_pages.run_id'], ),
    sa.ForeignKeyConstraint(['waybill_id', 'run_id'], ['waybills.id', 'waybills.run_id'], ),
    sa.PrimaryKeyConstraint('waybill_id', 'page_id'),
    sa.UniqueConstraint('run_id', 'page_id', name='uq_waybill_page_membership'),
    sa.UniqueConstraint('waybill_id', 'page_id', 'run_id', name='uq_waybill_page_run_identity'),
    sa.UniqueConstraint('waybill_id', 'position', name='uq_waybill_page_position')
    )
    op.create_table('extracted_fields',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('run_id', sa.Uuid(), nullable=False),
    sa.Column('waybill_id', sa.Uuid(), nullable=False),
    sa.Column('page_id', sa.Uuid(), nullable=False),
    sa.Column('class_id', sa.SmallInteger(), nullable=False),
    sa.Column('detection_id', sa.Text(), nullable=False),
    sa.Column('recognition_id', sa.Text(), nullable=False),
    sa.Column('normalization_id', sa.Text(), nullable=False),
    sa.Column('crop_key', sa.Text(), nullable=True),
    sa.Column('crop_sha256', sa.String(length=64), nullable=True),
    sa.Column('prediction', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=False),
    sa.CheckConstraint('class_id BETWEEN 0 AND 9 AND (crop_key IS NULL) = (crop_sha256 IS NULL)', name='ck_candidate_metadata'),
    sa.ForeignKeyConstraint(['waybill_id', 'page_id', 'run_id'], ['waybill_pages.waybill_id', 'waybill_pages.page_id', 'waybill_pages.run_id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('run_id', 'detection_id', name='uq_candidate_detection'),
    sa.UniqueConstraint('run_id', 'normalization_id', name='uq_candidate_normalization'),
    sa.UniqueConstraint('run_id', 'recognition_id', name='uq_candidate_recognition'),
    sa.UniqueConstraint('waybill_id', 'class_id', 'id', name='uq_candidate_field_identity')
    )
    op.create_table('review_events',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('waybill_id', sa.Uuid(), nullable=False),
    sa.Column('revision', sa.Integer(), nullable=False),
    sa.Column('kind', sa.String(length=16), nullable=False),
    sa.Column('operator_id', sa.String(length=128), nullable=False),
    sa.Column('class_id', sa.SmallInteger(), nullable=True),
    sa.Column('candidate_id', sa.Uuid(), nullable=True),
    sa.Column('request_hash', sa.String(length=64), nullable=False),
    sa.Column('payload', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=False),
    sa.CheckConstraint("kind IN ('correction','validate','confirm','reopen','reconcile') AND revision > 0", name='ck_review_kind'),
    sa.ForeignKeyConstraint(['waybill_id', 'class_id', 'candidate_id'], ['extracted_fields.waybill_id', 'extracted_fields.class_id', 'extracted_fields.id'], ),
    sa.ForeignKeyConstraint(['waybill_id'], ['waybills.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('waybill_id', 'revision', name='uq_review_revision')
    )
    op.create_table('confirmed_fields',
    sa.Column('waybill_id', sa.Uuid(), nullable=False),
    sa.Column('class_id', sa.SmallInteger(), nullable=False),
    sa.Column('candidate_id', sa.Uuid(), nullable=True),
    sa.Column('event_id', sa.Uuid(), nullable=False),
    sa.Column('confirmation_status', sa.String(length=24), nullable=False),
    sa.Column('value', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=True),
    sa.Column('revision', sa.Integer(), nullable=False),
    sa.CheckConstraint("class_id BETWEEN 0 AND 9 AND ((confirmation_status = 'confirmed' AND value IS NOT NULL) OR (confirmation_status = 'confirmed_empty' AND value IS NULL))", name='ck_confirmed_value'),
    sa.ForeignKeyConstraint(['event_id'], ['review_events.id'], ),
    sa.ForeignKeyConstraint(['waybill_id', 'class_id', 'candidate_id'], ['extracted_fields.waybill_id', 'extracted_fields.class_id', 'extracted_fields.id'], ),
    sa.ForeignKeyConstraint(['waybill_id'], ['waybills.id'], ),
    sa.PrimaryKeyConstraint('waybill_id', 'class_id')
    )
    op.create_table('validation_runs',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('waybill_id', sa.Uuid(), nullable=False),
    sa.Column('event_id', sa.Uuid(), nullable=True),
    sa.Column('revision', sa.Integer(), nullable=False),
    sa.Column('version', sa.String(length=32), nullable=False),
    sa.Column('reason', sa.String(length=48), nullable=False),
    sa.Column('context', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=False),
    sa.Column('snapshot', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=False),
    sa.CheckConstraint("revision >= 0 AND jsonb_typeof(snapshot -> 'validation_results') = 'array' AND jsonb_array_length(snapshot -> 'validation_results') = 12", name='ck_validation_rules'),
    sa.ForeignKeyConstraint(['event_id'], ['review_events.id'], ),
    sa.ForeignKeyConstraint(['waybill_id'], ['waybills.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('waybill_id', 'revision', name='uq_validation_revision')
    )


    op.execute("""CREATE FUNCTION reject_waybill_snapshot_change() RETURNS trigger
                LANGUAGE plpgsql AS $$ BEGIN
                RAISE EXCEPTION 'immutable stage 10 snapshot'; END; $$""")
    for table in ("document_pages", "waybill_pages", "extracted_fields", "review_events", "validation_runs"):
        op.execute(f"CREATE TRIGGER immutable_snapshot BEFORE UPDATE OR DELETE ON {table} "
                   "FOR EACH ROW EXECUTE FUNCTION reject_waybill_snapshot_change()")


def downgrade():
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM source_documents) THEN
            RAISE EXCEPTION 'stage 10 records exist; use a compatibility rollback or restore a verified backup';
        END IF;
    END; $$""")
    op.drop_table('validation_runs')
    op.drop_table('confirmed_fields')
    op.drop_table('review_events')
    op.drop_table('extracted_fields')
    op.drop_table('waybill_pages')
    op.drop_index('ix_waybill_source_created', table_name='waybills')
    op.drop_index('ix_waybill_review_created', table_name='waybills')
    op.drop_index('ix_waybill_plate_date', table_name='waybills')
    op.drop_table('waybills')
    op.drop_table('document_pages')
    op.drop_index('ix_ingests_source', table_name='source_ingests')
    op.drop_table('source_ingests')
    op.drop_index('ix_runs_source_created', table_name='processing_runs')
    op.drop_table('processing_runs')
    op.drop_constraint('fk_jobs_source', 'document_jobs', type_='foreignkey')
    op.drop_constraint('uq_jobs_source_identity', 'document_jobs', type_='unique')
    op.drop_constraint('uq_jobs_reprocess_key', 'document_jobs', type_='unique')
    op.drop_index('ix_document_jobs_lease', table_name='document_jobs')
    op.drop_column('document_jobs', 'heartbeat_at')
    op.drop_column('document_jobs', 'claimed_at')
    op.drop_column('document_jobs', 'lease_id')
    op.drop_column('document_jobs', 'request_key')
    op.drop_column('document_jobs', 'source_id')
    op.drop_index('ix_sources_created', table_name='source_documents')
    op.drop_table('source_documents')
    op.execute("DROP FUNCTION reject_waybill_snapshot_change()")
