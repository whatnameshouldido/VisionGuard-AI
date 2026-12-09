from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class InspectionResponse(BaseModel):
    id: UUID
    created_at: datetime
    image_filename: str
    image_size_bytes: int
    label: str
    confidence: float
    scores: dict[str, float]
    architecture: str
    inference_ms: float
