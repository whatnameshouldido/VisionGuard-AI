from datetime import timedelta
from uuid import UUID

from sqlalchemy import String, and_, func, literal, or_, select, union_all, update
from sqlalchemy.orm import Session

from app.models.inspections import (
    InspectionBatch, InspectionJob, InspectionResult, InspectionReview, InspectionStatus,
)
from app.services.sorting_policy import SortingDecision


MAX_ATTEMPTS = 3
LEASE_DURATION = timedelta(minutes=10)


def claimable():
    return or_(
        InspectionJob.status == InspectionStatus.PENDING,
        and_(
            InspectionJob.status == InspectionStatus.RUNNING,
            InspectionJob.lease_expires_at <= func.now(),
        ),
    )


def recoverable_ids(session: Session, limit: int):
    query = select(InspectionJob.id).where(claimable()).order_by(
        InspectionJob.created_at, InspectionJob.id
    ).limit(limit)
    return list(session.scalars(query))


def claim_inspection(session: Session, inspection_id: UUID) -> int | None:
    job = update(InspectionJob).where(InspectionJob.id == inspection_id, claimable())
    attempt = session.scalar(
        job.where(InspectionJob.attempts < MAX_ATTEMPTS).values(
            status=InspectionStatus.RUNNING,
            attempts=InspectionJob.attempts + 1,
            lease_expires_at=func.now() + LEASE_DURATION,
            error_code=None,
        ).returning(InspectionJob.attempts)
    )
    if attempt is not None:
        return attempt
    exhausted = session.scalar(
        job.where(InspectionJob.attempts >= MAX_ATTEMPTS).values(
            status=InspectionStatus.FAILED, lease_expires_at=None, error_code="attempts_exhausted"
        ).returning(InspectionJob.id)
    )
    return 0 if exhausted is not None else None


def finish_attempt(session: Session, inspection_id: UUID, attempt: int, status: InspectionStatus, error=None) -> bool:
    updated = session.scalar(
        update(InspectionJob).where(
            InspectionJob.id == inspection_id,
            InspectionJob.status == InspectionStatus.RUNNING,
            InspectionJob.attempts == attempt,
        ).values(status=status, error_code=error, lease_expires_at=None).returning(InspectionJob.id)
    )
    return updated is not None


def get_inspection(session: Session, inspection_id: UUID, *, lock: bool = False, owner: str | None = None):
    query = select(InspectionJob, InspectionResult).outerjoin(InspectionResult)
    if owner is not None:
        query = query.where(InspectionJob.demo_session_digest == owner)
    if lock:
        query = query.with_for_update(of=InspectionJob)
    return session.execute(query.where(InspectionJob.id == inspection_id)).one_or_none()


def list_used_model_versions(session: Session, limit: int, offset: int):
    def usage(kind, checkpoint, architecture):
        group_columns = (checkpoint,) if architecture is None else (checkpoint, architecture)
        architecture_column = literal(None, type_=String) if architecture is None else architecture
        return (
            select(
                literal(kind).label("kind"),
                checkpoint.label("checkpoint_sha256"),
                architecture_column.label("architecture"),
                func.count().label("inspection_count"),
                func.max(InspectionJob.created_at).label("last_inspection_created_at"),
            )
            .join_from(InspectionResult, InspectionJob, InspectionJob.id == InspectionResult.inspection_id)
            .where(InspectionJob.status == InspectionStatus.SUCCEEDED, checkpoint.is_not(None))
            .group_by(*group_columns)
        )

    classifier = usage(
        "classification", InspectionResult.classifier_checkpoint_sha256, InspectionResult.architecture,
    )
    detector = usage(
        "defect_detection", InspectionResult.defect_detection["checkpoint_sha256"].as_string(), None,
    )
    versions = union_all(classifier, detector).subquery()
    query = (
        select(versions)
        .order_by(
            versions.c.last_inspection_created_at.desc(), versions.c.kind,
            versions.c.checkpoint_sha256, versions.c.architecture,
        )
        .limit(limit)
        .offset(offset)
    )
    return session.execute(query).mappings().all()


def list_inspections(
    session: Session,
    limit: int,
    offset: int,
    *,
    status: InspectionStatus | None = None,
    filename: str | None = None,
    review_pending: bool = False,
    owner: str | None = None,
):
    query = (
        select(InspectionJob, InspectionResult)
        .outerjoin(InspectionResult)
        .order_by(InspectionJob.created_at.desc(), InspectionJob.id.desc())
        .limit(limit)
        .offset(offset)
    )
    query = filter_inspections(query, status=status, filename=filename, review_pending=review_pending)
    if owner is not None:
        query = query.where(InspectionJob.demo_session_digest == owner)
    return session.execute(query).all()


def filter_inspections(query, *, status=None, filename=None, review_pending=False):
    if status is not None:
        query = query.where(InspectionJob.status == status)
    if filename:
        query = query.where(InspectionJob.image_filename.icontains(filename, autoescape=True))
    if review_pending:
        has_review = select(InspectionReview.inspection_id).where(
            InspectionReview.inspection_id == InspectionJob.id
        ).correlate(InspectionJob).exists()
        query = query.where(
            InspectionJob.status == InspectionStatus.SUCCEEDED,
            InspectionResult.sorting_decision == SortingDecision.REVIEW_REQUIRED,
            ~has_review,
        )
    return query


def get_batch_inspections(session: Session, batch_id: UUID, *, owner: str | None = None):
    query = (
        select(InspectionBatch, InspectionJob, InspectionResult)
        .join(InspectionJob, InspectionJob.batch_id == InspectionBatch.id)
        .outerjoin(InspectionResult, InspectionResult.inspection_id == InspectionJob.id)
        .where(InspectionBatch.id == batch_id)
        .order_by(InspectionJob.batch_position)
    )
    if owner is not None:
        query = query.where(InspectionJob.demo_session_digest == owner)
    return session.execute(query).all()


def inspection_review_query(inspection_id: UUID):
    return select(InspectionReview).where(
        InspectionReview.inspection_id == inspection_id
    ).order_by(InspectionReview.revision.desc())
