from datetime import datetime, timezone
from pathlib import PureWindowsPath
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from sqlalchemy.orm import Session

from app.models.inspections import InspectionJob, InspectionResult
from app.repositories.inspections import get_inspection, list_inspections, save_inspection
from app.schemas.inspections import InspectionResponse
from ml.inference.classifier import InvalidImageError


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024
router = APIRouter(prefix="/api/v1", tags=["inspections"])


def get_session(request: Request):
    with request.app.state.session_factory() as session:
        yield session


DatabaseSession = Annotated[Session, Depends(get_session)]


def inspection_response(job: InspectionJob, result: InspectionResult) -> InspectionResponse:
    return InspectionResponse(
        id=job.id,
        created_at=job.created_at.astimezone(timezone.utc),
        image_filename=job.image_filename,
        image_size_bytes=job.image_size_bytes,
        label=result.label,
        confidence=result.confidence,
        scores=result.scores,
        architecture=result.architecture,
        inference_ms=result.inference_ms,
    )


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
def inspect_image(
    request: Request,
    response: Response,
    image: Annotated[UploadFile, File()],
    session: DatabaseSession,
) -> InspectionResponse:
    if image.size is not None and image.size > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MiB limit.")
    if not image.size:
        raise HTTPException(status_code=400, detail="Image is empty.")
    created_at = datetime.now(timezone.utc)
    try:
        prediction = request.app.state.classifier.predict(image.file)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    job = InspectionJob(
        id=uuid4(),
        created_at=created_at,
        image_filename=PureWindowsPath(image.filename or "").name or "image",
        image_size_bytes=image.size,
    )
    result = InspectionResult(
        inspection_id=job.id,
        label=prediction.label,
        confidence=prediction.confidence,
        scores=prediction.scores,
        architecture=prediction.architecture,
        inference_ms=prediction.inference_ms,
    )
    payload = inspection_response(job, result)
    with session.begin():
        save_inspection(session, job, result)
    response.headers["Location"] = request.url_for(
        "read_inspection", inspection_id=payload.id
    ).path
    return payload


@router.get("/inspections/{inspection_id}", response_model=InspectionResponse)
def read_inspection(inspection_id: UUID, session: DatabaseSession) -> InspectionResponse:
    record = get_inspection(session, inspection_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return inspection_response(*record)


@router.get("/inspections", response_model=list[InspectionResponse])
def read_inspections(
    session: DatabaseSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[InspectionResponse]:
    return [inspection_response(*record) for record in list_inspections(session, limit, offset)]
