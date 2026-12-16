from collections import Counter
from datetime import datetime, timezone
from pathlib import PureWindowsPath
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from sqlalchemy.orm import Session

from app.models.inspections import InspectionBatch, InspectionJob, InspectionResult, InspectionStatus
from app.repositories.inspections import get_batch_inspections, get_inspection, list_inspections
from app.schemas.inspections import (
    BatchAccepted, BatchResponse, BatchStatus, InspectionAccepted, InspectionResponse,
)
from app.services.inspection_submission import submit_inspections
from ml.inference.classifier import InvalidImageError, read_rgb


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024
MAX_BATCH_FILES = 10
router = APIRouter(prefix="/api/v1", tags=["inspections"])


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
            "sorting_decision": result.sorting_decision,
            "sorting_policy_version": result.sorting_policy_version,
        }
        if result is not None else {}
    )
    return InspectionResponse(
        **inspection_accepted(job).model_dump(), attempts=job.attempts,
        error_code=job.error_code, **fields,
    )


def prepare_job(image: UploadFile, created_at: datetime) -> InspectionJob:
    if image.size is not None and image.size > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MiB limit.")
    if not image.size:
        raise HTTPException(status_code=400, detail="Image is empty.")
    try:
        read_rgb(image.file).close()
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return InspectionJob(
        id=uuid4(),
        created_at=created_at,
        image_filename=PureWindowsPath(image.filename or "").name or "image",
        image_size_bytes=image.size,
        status=InspectionStatus.PENDING,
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
    job = prepare_job(image, datetime.now(timezone.utc))
    payload = inspection_accepted(job)
    submit_inspections(session, [(job, image.file)])
    response.headers["Location"] = request.url_for(
        "read_inspection", inspection_id=payload.id
    ).path
    return payload


@router.post(
    "/inspection-batches",
    response_model=BatchAccepted,
    status_code=202,
    max_body_size=MAX_BATCH_FILES * MAX_IMAGE_BYTES + MULTIPART_OVERHEAD_BYTES,
    form_limits={"max_files": MAX_BATCH_FILES, "max_fields": 0},
    responses={
        400: {"description": "Invalid image or multipart form"},
        413: {"description": "Upload too large"},
    },
)
def inspect_batch(
    request: Request,
    response: Response,
    images: Annotated[list[UploadFile], File(min_length=1)],
    session: DatabaseSession,
) -> BatchAccepted:
    created_at = datetime.now(timezone.utc)
    batch_id = uuid4()
    uploads = []
    for position, image in enumerate(images):
        try:
            job = prepare_job(image, created_at)
        except HTTPException as error:
            raise HTTPException(
                status_code=error.status_code,
                detail={"file_index": position, "message": error.detail},
            ) from error
        job.batch_id = batch_id
        job.batch_position = position
        uploads.append((job, image.file))

    payload = BatchAccepted(
        id=batch_id, created_at=created_at, status=BatchStatus.PENDING,
        total=len(uploads), jobs=[inspection_accepted(job) for job, _ in uploads],
    )
    submit_inspections(
        session, uploads, batch=InspectionBatch(id=batch_id, created_at=created_at)
    )
    response.headers["Location"] = request.url_for("read_batch", batch_id=batch_id).path
    return payload


@router.get("/inspection-batches/{batch_id}", response_model=BatchResponse)
def read_batch(batch_id: UUID, session: DatabaseSession) -> BatchResponse:
    records = get_batch_inspections(session, batch_id)
    if not records:
        raise HTTPException(status_code=404, detail="Inspection batch not found.")
    batch = records[0][0]
    jobs = [inspection_response(job, result) for _, job, result in records]
    counts = Counter(job.status for job in jobs)
    pending = counts[InspectionStatus.PENDING]
    running = counts[InspectionStatus.RUNNING]
    succeeded = counts[InspectionStatus.SUCCEEDED]
    failed = counts[InspectionStatus.FAILED]
    if pending == len(jobs):
        status = BatchStatus.PENDING
    elif pending or running:
        status = BatchStatus.RUNNING
    elif failed == len(jobs):
        status = BatchStatus.FAILED
    elif failed:
        status = BatchStatus.PARTIAL_FAILURE
    else:
        status = BatchStatus.SUCCEEDED
    return BatchResponse(
        id=batch.id, created_at=batch.created_at.astimezone(timezone.utc),
        status=status, total=len(jobs), pending=pending, running=running,
        succeeded=succeeded, failed=failed, jobs=jobs,
    )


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
    status: InspectionStatus | None = None,
    filename: Annotated[str | None, Query(max_length=255)] = None,
) -> list[InspectionResponse]:
    records = list_inspections(
        session, limit, offset, status=status, filename=filename.strip() if filename else None
    )
    return [inspection_response(*record) for record in records]
