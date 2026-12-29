"""공개 데모 검사에 세션 소유자를 기록한다."""

from alembic import op
import sqlalchemy as sa


revision = "0009_demo_inspection_owner"
down_revision = "0008_classifier_backend"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("inspection_jobs", sa.Column("demo_session_digest", sa.String(64), nullable=True))
    op.create_index("ix_inspection_jobs_demo_session_created", "inspection_jobs", ["demo_session_digest", "created_at"])


def downgrade():
    op.drop_index("ix_inspection_jobs_demo_session_created", table_name="inspection_jobs")
    op.drop_column("inspection_jobs", "demo_session_digest")
