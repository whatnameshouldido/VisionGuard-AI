from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


class InspectionJob(Base):
    __tablename__ = "inspection_jobs"
    __table_args__ = (
        CheckConstraint("image_size_bytes > 0", name="ck_inspection_jobs_image_size_positive"),
        Index("ix_inspection_jobs_created_at_id", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    image_filename: Mapped[str]
    image_size_bytes: Mapped[int]


class InspectionResult(Base):
    __tablename__ = "inspection_results"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_inspection_results_confidence"),
        CheckConstraint("inference_ms >= 0", name="ck_inspection_results_inference_ms"),
    )

    inspection_id: Mapped[UUID] = mapped_column(
        ForeignKey("inspection_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    label: Mapped[str]
    confidence: Mapped[float]
    scores: Mapped[dict[str, float]] = mapped_column(JSONB)
    architecture: Mapped[str]
    inference_ms: Mapped[float]
