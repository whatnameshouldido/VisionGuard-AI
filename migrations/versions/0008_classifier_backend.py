"""검사 결과에 분류 실행 환경을 기록한다."""

from alembic import op
from sqlalchemy import Column, String


revision = "0008_classifier_backend"
down_revision = "0007_classifier_checkpoint"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("inspection_results", Column("classifier_backend", String()))


def downgrade():
    op.drop_column("inspection_results", "classifier_backend")
