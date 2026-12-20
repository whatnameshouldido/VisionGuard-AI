from sqlalchemy import Date, and_, cast, func, select

from app.models.inspections import InspectionJob, InspectionResult, InspectionReview
from app.repositories.inspections import filter_inspections


def report_query(*columns, start=None, end=None):
    latest_revision = (
        select(func.max(InspectionReview.revision))
        .where(InspectionReview.inspection_id == InspectionJob.id)
        .correlate(InspectionJob)
        .scalar_subquery()
    )
    query = (
        select(*columns)
        .select_from(InspectionJob)
        .outerjoin(InspectionResult, InspectionResult.inspection_id == InspectionJob.id)
        .outerjoin(InspectionReview, and_(
            InspectionReview.inspection_id == InspectionJob.id,
            InspectionReview.revision == latest_revision,
        ))
    )
    if start is not None:
        query = query.where(InspectionJob.created_at >= start)
    if end is not None:
        query = query.where(InspectionJob.created_at < end)
    return query


def summary_rows(session, start, end):
    day = cast(func.timezone("Asia/Seoul", InspectionJob.created_at), Date)
    categories = (day, InspectionJob.status, InspectionResult.sorting_decision, InspectionReview.decision)
    query = report_query(*categories, func.count(), start=start, end=end).group_by(*categories)
    return session.execute(query).all()


def export_rows(session, start, end, *, status, filename, review_pending):
    query = report_query(InspectionJob, InspectionResult, InspectionReview, start=start, end=end)
    query = filter_inspections(query, status=status, filename=filename, review_pending=review_pending)
    query = query.order_by(InspectionJob.created_at.desc(), InspectionJob.id.desc())
    return session.execute(query.execution_options(yield_per=500))
