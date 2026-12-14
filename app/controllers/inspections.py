import logging
from datetime import datetime, timezone
from pathlib import PureWindowsPath
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from kombu.exceptions import OperationalError
from sqlalchemy.orm import Session

from app.core.inspection_storage import store_upload
from app.models.inspections import InspectionJob, InspectionResult, InspectionStatus
from app.repositories.inspections import get_inspection, list_inspections
from app.schemas.inspections import InspectionAccepted, InspectionResponse
from ml.inference.classifier import InvalidImageError, read_rgb
from worker.celery_app import publish_inspection


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024
router = APIRouter(prefix="/api/v1", tags=["inspections"])
logger = logging.getLogger(__name__)


def get_session(request: Request):
    with request.app.state.session_factory() as session:
        yield session


DatabaseSession = Annotated[Session, Depends(get_session)]


def inspection_accepted(job: InspectionJob) -> InspectionAccepted:
    return InspectionAccepted(
        id=job.id,
        created_at=job.created_at.astimezone(timezone.utc),
        image_filename=job.image_filename,
        image_size_bytes=job.image_size_bytes,
        status=job.status,
    )


def inspection_response(job: InspectionJob, result: InspectionResult | None) -> InspectionResponse:
    fields = (
        {
            "label": result.label,
            "confidence": result.confidence,
            "scores": result.scores,
            "architecture": result.architecture,
            "inference_ms": result.inference_ms,
        }
        if result is not None else {}
    )
    return InspectionResponse(
        **inspection_accepted(job).model_dump(), attempts=job.attempts,
        error_code=job.error_code, **fields,
    )


@router.post(
    "/inspections",
    response_model=InspectionAccepted,
    status_code=202,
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
) -> InspectionAccepted:
    if image.size is not None and image.size > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MiB limit.")
    if not image.size:
        raise HTTPException(status_code=400, detail="Image is empty.")
    created_at = datetime.now(timezone.utc)
    try:
        read_rgb(image.file).close()
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    job = InspectionJob(
        id=uuid4(),
        created_at=created_at,
        image_filename=PureWindowsPath(image.filename or "").name or "image",
        image_size_bytes=image.size,
        status=InspectionStatus.PENDING,
    )
    payload = inspection_accepted(job)
    with session.begin():
        session.add(job)
        session.flush()
        store_upload(payload.id, image.file)
    try:
        publish_inspection(payload.id)
    except OperationalError:
        logger.exception("Inspection %s stored but could not be published", payload.id)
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
