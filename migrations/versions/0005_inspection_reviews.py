"""담당자 재검토 및 변경 이력을 저장한다."""

import sqlalchemy as sa
from alembic import op


revision = "0005_inspection_reviews"
down_revision = "0004_inspection_sorting"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "inspection_reviews",
        sa.Column("inspection_id", sa.Uuid(), primary_key=True),
        sa.Column("revision", sa.Integer(), primary_key=True),
        sa.Column("decision", sa.String(), nullable=False),
        sa.Column("reviewer", sa.String(80), nullable=False),
        sa.Column("reason", sa.String(1000), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["inspection_id"], ["inspection_results.inspection_id"], ondelete="CASCADE"
        ),
        sa.CheckConstraint("revision > 0", name="ck_inspection_reviews_positive_revision"),
        sa.CheckConstraint(
            "decision IN ('PASS', 'REJECT')",
            name="ck_inspection_reviews_decision",
        ),
    )


def downgrade():
    op.drop_table("inspection_reviews")
