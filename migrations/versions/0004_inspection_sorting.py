"""Record the automatic sorting decision and its policy version."""

import sqlalchemy as sa
from alembic import op


revision = "0004_inspection_sorting"
down_revision = "0003_inspection_batches"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("inspection_results", sa.Column("sorting_decision", sa.String()))
    op.add_column("inspection_results", sa.Column("sorting_policy_version", sa.String()))
    op.create_check_constraint(
        "ck_inspection_results_sorting",
        "inspection_results",
        "(sorting_decision IS NULL AND sorting_policy_version IS NULL) OR "
        "(sorting_decision IS NOT NULL AND sorting_policy_version IS NOT NULL "
        "AND sorting_decision IN ('PASS_CANDIDATE', 'REVIEW_REQUIRED', 'REJECT_CANDIDATE'))",
    )


def downgrade():
    op.drop_constraint("ck_inspection_results_sorting", "inspection_results", type_="check")
    op.drop_column("inspection_results", "sorting_policy_version")
    op.drop_column("inspection_results", "sorting_decision")
