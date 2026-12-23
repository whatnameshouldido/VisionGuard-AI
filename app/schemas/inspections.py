from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.models.inspections import InspectionStatus
from app.services.sorting_policy import SortingDecision


class InspectionAccepted(BaseModel):
    id: UUID
    created_at: datetime
    image_filename: str
    image_size_bytes: int
    status: InspectionStatus


class DetectedDefect(BaseModel):
    label: Literal["scratch", "pest_damage"]
    confidence: float
    box: tuple[float, float, float, float] = Field(description="0~1로 정규화한 x1, y1, x2, y2 좌표")


class DefectDetection(BaseModel):
    checkpoint_sha256: str
    confidence_threshold: float
    defects: list[DetectedDefect]
    preview_available: bool


class UsedModelVersion(BaseModel):
    kind: Literal["classification", "defect_detection"]
    checkpoint_sha256: str
    architecture: str | None
    inspection_count: int
    last_inspection_created_at: datetime


class InspectionResponse(InspectionAccepted):
    attempts: int
    error_code: str | None
    label: str | None = None
    confidence: float | None = None
    scores: dict[str, float] | None = None
    architecture: str | None = None
    classifier_checkpoint_sha256: str | None = None
    classifier_backend: Literal["onnx_runtime", "pytorch"] | None = None
    inference_ms: float | None = None
    sorting_decision: SortingDecision | None = None
    sorting_policy_version: str | None = None
    defect_detection: DefectDetection | None = None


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


ReviewDecision = Literal["PASS", "REJECT"]


class ReviewSubmission(BaseModel):
    decision: ReviewDecision
    reviewer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    expected_revision: Annotated[int, Field(ge=0)]


class ReviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    inspection_id: UUID
    revision: int
    decision: ReviewDecision
    reviewer: str
    reason: str
    created_at: datetime
