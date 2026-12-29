from datetime import datetime
from enum import StrEnum
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


class InspectionStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class InspectionBatch(Base):
    __tablename__ = "inspection_batches"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class InspectionJob(Base):
    __tablename__ = "inspection_jobs"
    __table_args__ = (
        CheckConstraint("image_size_bytes > 0", name="ck_inspection_jobs_image_size_positive"),
        CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="ck_inspection_jobs_status",
        ),
        Index("ix_inspection_jobs_created_at_id", "created_at", "id"),
        Index("ix_inspection_jobs_demo_session_created", "demo_session_digest", "created_at"),
        UniqueConstraint("batch_id", "batch_position", name="uq_inspection_jobs_batch_position"),
        CheckConstraint(
            "(batch_id IS NULL AND batch_position IS NULL) OR "
            "(batch_id IS NOT NULL AND batch_position IS NOT NULL AND batch_position >= 0)",
            name="ck_inspection_jobs_batch_position",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    image_filename: Mapped[str]
    image_size_bytes: Mapped[int]
    demo_session_digest: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(server_default="PENDING")
    attempts: Mapped[int] = mapped_column(server_default="0")
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None]
    batch_id: Mapped[UUID | None] = mapped_column(ForeignKey("inspection_batches.id"))
    batch_position: Mapped[int | None]


class InspectionResult(Base):
    __tablename__ = "inspection_results"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_inspection_results_confidence"),
        CheckConstraint("inference_ms >= 0", name="ck_inspection_results_inference_ms"),
        CheckConstraint(
            "(sorting_decision IS NULL AND sorting_policy_version IS NULL) OR "
            "(sorting_decision IS NOT NULL AND sorting_policy_version IS NOT NULL "
            "AND sorting_decision IN ('PASS_CANDIDATE', 'REVIEW_REQUIRED', 'REJECT_CANDIDATE'))",
            name="ck_inspection_results_sorting",
        ),
    )

    inspection_id: Mapped[UUID] = mapped_column(
        ForeignKey("inspection_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    label: Mapped[str]
    confidence: Mapped[float]
    scores: Mapped[dict[str, float]] = mapped_column(JSONB)
    architecture: Mapped[str]
    classifier_checkpoint_sha256: Mapped[str | None] = mapped_column(String(64))
    classifier_backend: Mapped[str | None]
    inference_ms: Mapped[float]
    sorting_decision: Mapped[str | None]
    sorting_policy_version: Mapped[str | None]
    defect_detection: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))


class InspectionReview(Base):
    __tablename__ = "inspection_reviews"
    __table_args__ = (
        CheckConstraint("revision > 0", name="ck_inspection_reviews_positive_revision"),
        CheckConstraint(
            "decision IN ('PASS', 'REJECT')",
            name="ck_inspection_reviews_decision",
        ),
    )

    inspection_id: Mapped[UUID] = mapped_column(
        ForeignKey("inspection_results.inspection_id", ondelete="CASCADE"), primary_key=True
    )
    revision: Mapped[int] = mapped_column(primary_key=True)
    decision: Mapped[str]
    reviewer: Mapped[str] = mapped_column(String(80))
    reason: Mapped[str] = mapped_column(String(1000))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
