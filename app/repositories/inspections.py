from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.inspections import InspectionJob, InspectionResult


def save_inspection(session: Session, job: InspectionJob, result: InspectionResult) -> None:
    session.add(job)
    session.flush()
    session.add(result)


def get_inspection(session: Session, inspection_id: UUID):
    query = select(InspectionJob, InspectionResult).join(InspectionResult)
    return session.execute(query.where(InspectionJob.id == inspection_id)).one_or_none()


def list_inspections(session: Session, limit: int, offset: int):
    query = (
        select(InspectionJob, InspectionResult)
        .join(InspectionResult)
        .order_by(InspectionJob.created_at.desc(), InspectionJob.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return session.execute(query).all()
