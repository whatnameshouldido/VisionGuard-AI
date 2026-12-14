"""Add status, attempt count and worker lease to inspection jobs."""

import sqlalchemy as sa
from alembic import op


revision = "0002_inspection_status"
down_revision = "0001_inspections"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("inspection_jobs", sa.Column("status", sa.String(), nullable=False, server_default="SUCCEEDED"))
    op.alter_column("inspection_jobs", "status", server_default="PENDING")
    op.add_column("inspection_jobs", sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("inspection_jobs", sa.Column("lease_expires_at", sa.DateTime(timezone=True)))
    op.add_column("inspection_jobs", sa.Column("error_code", sa.String()))
    op.create_check_constraint(
        "ck_inspection_jobs_status", "inspection_jobs",
        "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
    )


def downgrade():
    # The previous schema only represents inspections with a completed result.
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM inspection_jobs WHERE status <> 'SUCCEEDED') THEN
                RAISE EXCEPTION 'Resolve non-succeeded inspections before downgrading.';
            END IF;
        END;
        $$;
    """)
    op.drop_constraint("ck_inspection_jobs_status", "inspection_jobs", type_="check")
    for column in ("error_code", "lease_expires_at", "attempts", "status"):
        op.drop_column("inspection_jobs", column)
