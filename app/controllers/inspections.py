from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.schemas.inspections import InspectionResponse
from ml.inference.classifier import InvalidImageError


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024
router = APIRouter(prefix="/api/v1", tags=["inspections"])


@router.post(
    "/inspections",
    response_model=InspectionResponse,
    max_body_size=MAX_IMAGE_BYTES + MULTIPART_OVERHEAD_BYTES,
    form_limits={"max_files": 1, "max_fields": 0},
    responses={
        400: {"description": "Invalid image or multipart form"},
        413: {"description": "Upload too large"},
    },
)
def inspect_image(request: Request, image: Annotated[UploadFile, File()]):
    if image.size is not None and image.size > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MiB limit.")
    try:
        return request.app.state.classifier.predict(image.file)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
