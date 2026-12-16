from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel

from app.models.inspections import InspectionStatus
from app.services.sorting_policy import SortingDecision


class InspectionAccepted(BaseModel):
    id: UUID
    created_at: datetime
    image_filename: str
    image_size_bytes: int
    status: InspectionStatus


class InspectionResponse(InspectionAccepted):
    attempts: int
    error_code: str | None
    label: str | None = None
    confidence: float | None = None
    scores: dict[str, float] | None = None
    architecture: str | None = None
    inference_ms: float | None = None
    sorting_decision: SortingDecision | None = None
    sorting_policy_version: str | None = None


class BatchStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    PARTIAL_FAILURE = "PARTIAL_FAILURE"
    FAILED = "FAILED"


class BatchAccepted(BaseModel):
    id: UUID
    created_at: datetime
    status: BatchStatus
    total: int
    jobs: list[InspectionAccepted]


class BatchResponse(BatchAccepted):
    pending: int
    running: int
    succeeded: int
    failed: int
    jobs: list[InspectionResponse]
