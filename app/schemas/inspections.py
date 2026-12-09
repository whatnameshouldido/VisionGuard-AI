from pydantic import BaseModel


class InspectionResponse(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    architecture: str
    inference_ms: float
