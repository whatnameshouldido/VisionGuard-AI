from collections import Counter
from datetime import datetime, timezone
from pathlib import PureWindowsPath
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.controllers.demo import InspectionOwner, require_management
from app.core.demo import DEMO_FILE_MIB, DEMO_MAX_FILES, DEMO_MAX_PIXELS
from app.core.inspection_storage import defect_preview_path
from app.models.inspections import (
    InspectionBatch, InspectionJob, InspectionResult, InspectionReview, InspectionStatus,
)
from app.repositories.inspections import (
    get_batch_inspections, get_inspection, inspection_review_query, list_inspections, list_used_model_versions,
)
from app.schemas.inspections import (
    BatchAccepted, BatchResponse, BatchStatus, DefectDetection, InspectionAccepted, InspectionResponse,
    ReviewResponse, ReviewSubmission, UsedModelVersion,
)
from app.services.inspection_submission import submit_inspections
from app.services.sorting_policy import SortingDecision
from ml.inference.classifier import ImagePixelLimitError, InvalidImageError, read_rgb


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
            "classifier_checkpoint_sha256": result.classifier_checkpoint_sha256,
            "classifier_backend": result.classifier_backend,
            "inference_ms": result.inference_ms,
            "sorting_decision": result.sorting_decision,
            "sorting_policy_version": result.sorting_policy_version,
        }
        if result is not None else {}
    )
    if result is not None and result.defect_detection is not None:
        detection = result.defect_detection
        fields["defect_detection"] = DefectDetection(
            checkpoint_sha256=detection["checkpoint_sha256"],
            confidence_threshold=detection["confidence_threshold"],
            defects=detection["defects"],
            preview_available=detection["preview_attempt"] is not None,
        )
    return InspectionResponse(
        **inspection_accepted(job).model_dump(), attempts=job.attempts,
        error_code=job.error_code, **fields,
    )


def prepare_job(image: UploadFile, created_at: datetime, owner: str | None) -> InspectionJob:
    max_bytes = DEMO_FILE_MIB * 1024 * 1024 if owner else MAX_IMAGE_BYTES
    if image.size is not None and image.size > max_bytes:
        raise HTTPException(status_code=413, detail="Image exceeds the upload size limit.")
    if not image.size:
        raise HTTPException(status_code=400, detail="Image is empty.")
    try:
        read_rgb(image.file, max_pixels=DEMO_MAX_PIXELS if owner else None).close()
    except ImagePixelLimitError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return InspectionJob(
        id=uuid4(),
        created_at=created_at,
        image_filename=PureWindowsPath(image.filename or "").name or "image",
        image_size_bytes=image.size,
        demo_session_digest=owner,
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
    owner: InspectionOwner,
) -> InspectionAccepted:
    job = prepare_job(image, datetime.now(timezone.utc), owner)
    payload = inspection_accepted(job)
    submit_inspections(session, [(job, image.file)], owner=owner)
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
    owner: InspectionOwner,
) -> BatchAccepted:
    if owner and len(images) > DEMO_MAX_FILES:
        raise HTTPException(status_code=413, detail="Too many images in this demo request.")
    created_at = datetime.now(timezone.utc)
    batch_id = uuid4()
    uploads = []
    for position, image in enumerate(images):
        try:
            job = prepare_job(image, created_at, owner)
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
        session, uploads, batch=InspectionBatch(id=batch_id, created_at=created_at), owner=owner,
    )
    response.headers["Location"] = request.url_for("read_batch", batch_id=batch_id).path
    return payload


@router.get("/inspection-batches/{batch_id}", response_model=BatchResponse)
def read_batch(batch_id: UUID, session: DatabaseSession, owner: InspectionOwner) -> BatchResponse:
    records = get_batch_inspections(session, batch_id, owner=owner)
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
def read_inspection(inspection_id: UUID, session: DatabaseSession, owner: InspectionOwner) -> InspectionResponse:
    record = get_inspection(session, inspection_id, owner=owner)
    if record is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return inspection_response(*record)


@router.get("/models", response_model=list[UsedModelVersion], dependencies=[Depends(require_management)])
def read_model_versions(
    session: DatabaseSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[UsedModelVersion]:
    return [UsedModelVersion.model_validate(row) for row in list_used_model_versions(session, limit, offset)]


@router.get("/inspections/{inspection_id}/defect-preview", response_class=FileResponse)
def read_defect_preview(inspection_id: UUID, session: DatabaseSession, owner: InspectionOwner) -> FileResponse:
    record = get_inspection(session, inspection_id, owner=owner)
    if record is None or record[1] is None or record[1].defect_detection is None:
        raise HTTPException(status_code=404, detail="결함 미리보기가 없습니다.")
    attempt = record[1].defect_detection["preview_attempt"]
    if attempt is None:
        raise HTTPException(status_code=404, detail="결함 미리보기가 없습니다.")
    path = defect_preview_path(inspection_id, attempt)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="결함 미리보기 파일을 찾을 수 없습니다.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


def require_reviewable_inspection(session: Session, inspection_id: UUID, *, lock: bool = False) -> None:
    record = get_inspection(session, inspection_id, lock=lock)
    if record is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    job, result = record
    if (
        job.status != InspectionStatus.SUCCEEDED
        or result is None
        or result.sorting_decision != SortingDecision.REVIEW_REQUIRED
    ):
        raise HTTPException(status_code=409, detail="Inspection is not eligible for review.")


@router.get("/inspections/{inspection_id}/reviews", response_model=list[ReviewResponse],
            dependencies=[Depends(require_management)])
def read_reviews(inspection_id: UUID, session: DatabaseSession) -> list[ReviewResponse]:
    require_reviewable_inspection(session, inspection_id)
    reviews = session.scalars(inspection_review_query(inspection_id))
    return [ReviewResponse.model_validate(review) for review in reviews]


@router.post("/inspections/{inspection_id}/reviews", response_model=ReviewResponse, status_code=201,
             dependencies=[Depends(require_management)])
def record_review(
    inspection_id: UUID, submission: ReviewSubmission, session: DatabaseSession
) -> ReviewResponse:
    with session.begin():
        require_reviewable_inspection(session, inspection_id, lock=True)
        latest = session.scalar(inspection_review_query(inspection_id).limit(1))
        revision = latest.revision if latest else 0
        if revision != submission.expected_revision:
            raise HTTPException(status_code=409, detail="A newer review already exists.")
        review = InspectionReview(
            inspection_id=inspection_id,
            revision=revision + 1,
            decision=submission.decision,
            reviewer=submission.reviewer,
            reason=submission.reason,
            created_at=datetime.now(timezone.utc),
        )
        session.add(review)
        payload = ReviewResponse.model_validate(review)
    return payload


@router.get("/inspections", response_model=list[InspectionResponse])
def read_inspections(
    session: DatabaseSession,
    owner: InspectionOwner,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: InspectionStatus | None = None,
    filename: Annotated[str | None, Query(max_length=255)] = None,
    review_pending: bool = False,
) -> list[InspectionResponse]:
    records = list_inspections(
        session, limit, offset, status=status,
        filename=filename.strip() if filename else None, review_pending=review_pending, owner=owner,
    )
    return [inspection_response(*record) for record in records]
