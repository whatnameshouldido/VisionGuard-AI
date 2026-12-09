"""Create inspection jobs and results."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB


revision = "0001_inspections"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "inspection_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("image_filename", sa.String(), nullable=False),
        sa.Column("image_size_bytes", sa.Integer(), nullable=False),
        sa.CheckConstraint("image_size_bytes > 0", name="ck_inspection_jobs_image_size_positive"),
    )
    op.create_index("ix_inspection_jobs_created_at_id", "inspection_jobs", ["created_at", "id"])
    op.create_table(
        "inspection_results",
        sa.Column("inspection_id", sa.Uuid(), primary_key=True),
        sa.Column("label", sa.String(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("scores", JSONB(), nullable=False),
        sa.Column("architecture", sa.String(), nullable=False),
        sa.Column("inference_ms", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["inspection_id"], ["inspection_jobs.id"], ondelete="CASCADE"),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_inspection_results_confidence"),
        sa.CheckConstraint("inference_ms >= 0", name="ck_inspection_results_inference_ms"),
    )


def downgrade():
    op.drop_table("inspection_results")
    op.drop_index("ix_inspection_jobs_created_at_id", table_name="inspection_jobs")
    op.drop_table("inspection_jobs")
