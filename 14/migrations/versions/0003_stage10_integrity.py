"""Protect completed runs and persist idempotent upload responses."""

from alembic import op
import sqlalchemy as sa

revision = "0003_stage10_integrity"
down_revision = "0002_stage10"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("source_ingests", sa.Column("duplicate", sa.Boolean(), server_default=sa.false(), nullable=False))
    op.execute("""UPDATE source_ingests SET duplicate = true WHERE id IN (
        SELECT id FROM (SELECT id, row_number() OVER (PARTITION BY source_id ORDER BY created_at, id) AS n
                        FROM source_ingests) AS ordered WHERE n > 1
    )""")
    op.create_check_constraint(
        "ck_waybill_confirmation", "waybills",
        "(review_status = 'confirmed' AND confirmed_at IS NOT NULL AND confirmed_by IS NOT NULL"
        " AND confirmed_revision IS NOT NULL AND confirmed_revision = revision)"
        " OR (review_status = 'draft' AND confirmed_at IS NULL AND confirmed_by IS NULL AND confirmed_revision IS NULL)",
    )
    op.execute("""CREATE FUNCTION reject_closed_processing_change() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP = 'DELETE' OR OLD.status <> 'processing' THEN
            RAISE EXCEPTION 'immutable stage 10 processing run';
          END IF;
          RETURN NEW;
        END; $$""")
    op.execute("CREATE TRIGGER immutable_closed_processing BEFORE UPDATE OR DELETE ON processing_runs "
               "FOR EACH ROW EXECUTE FUNCTION reject_closed_processing_change()")


def downgrade():
    op.execute("DROP TRIGGER immutable_closed_processing ON processing_runs")
    op.execute("DROP FUNCTION reject_closed_processing_change()")
    op.drop_constraint("ck_waybill_confirmation", "waybills", type_="check")
    op.drop_column("source_ingests", "duplicate")
