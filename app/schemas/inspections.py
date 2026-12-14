from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.models.inspections import InspectionStatus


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
