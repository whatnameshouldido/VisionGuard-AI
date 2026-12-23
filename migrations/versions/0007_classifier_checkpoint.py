"""검사 결과에 분류 체크포인트 해시를 기록한다."""

from alembic import op
from sqlalchemy import Column, String


revision = "0007_classifier_checkpoint"
down_revision = "0006_defect_detection"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("inspection_results", Column("classifier_checkpoint_sha256", String(64)))


def downgrade():
    op.drop_column("inspection_results", "classifier_checkpoint_sha256")
