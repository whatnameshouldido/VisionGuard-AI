"""Group individual inspection jobs into batches."""

import sqlalchemy as sa
from alembic import op


revision = "0003_inspection_batches"
down_revision = "0002_inspection_status"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "inspection_batches",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.add_column("inspection_jobs", sa.Column("batch_id", sa.Uuid()))
    op.add_column("inspection_jobs", sa.Column("batch_position", sa.Integer()))
    op.create_foreign_key(
        "fk_inspection_jobs_batch_id", "inspection_jobs", "inspection_batches",
        ["batch_id"], ["id"],
    )
    op.create_unique_constraint(
        "uq_inspection_jobs_batch_position", "inspection_jobs", ["batch_id", "batch_position"]
    )
    op.create_check_constraint(
        "ck_inspection_jobs_batch_position", "inspection_jobs",
        "(batch_id IS NULL AND batch_position IS NULL) OR "
        "(batch_id IS NOT NULL AND batch_position IS NOT NULL AND batch_position >= 0)",
    )


def downgrade():
    op.drop_constraint("ck_inspection_jobs_batch_position", "inspection_jobs", type_="check")
    op.drop_constraint("uq_inspection_jobs_batch_position", "inspection_jobs", type_="unique")
    op.drop_constraint("fk_inspection_jobs_batch_id", "inspection_jobs", type_="foreignkey")
    op.drop_column("inspection_jobs", "batch_position")
    op.drop_column("inspection_jobs", "batch_id")
    op.drop_table("inspection_batches")
