"""검사 결과에 표면 결함 탐지 정보를 저장한다."""

from alembic import op
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB


revision = "0006_defect_detection"
down_revision = "0005_inspection_reviews"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("inspection_results", Column("defect_detection", JSONB(none_as_null=True)))


def downgrade():
    op.drop_column("inspection_results", "defect_detection")
