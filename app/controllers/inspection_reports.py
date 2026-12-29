from datetime import date, datetime, time, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.controllers.demo import require_management
from app.controllers.inspections import DatabaseSession
from app.models.inspections import InspectionStatus
from app.repositories.inspection_reports import export_rows, summary_rows
from app.services.inspection_reporting import KST, csv_chunks, summarize


router = APIRouter(prefix="/api/v1", tags=["inspection reports"], dependencies=[Depends(require_management)])


def date_bounds(date_from: date | None, date_to: date | None):
    if date_from and date_to and date_from > date_to:
        raise HTTPException(status_code=422, detail="시작일은 종료일보다 늦을 수 없습니다.")
    start = datetime.combine(date_from, time.min, tzinfo=KST) if date_from else None
    end = (
        datetime.combine(date_to + timedelta(days=1), time.min, tzinfo=KST)
        if date_to and date_to < date.max else None
    )
    return start, end


@router.get("/dashboard/summary")
def inspection_summary(session: DatabaseSession, date_from: date, date_to: date):
    start, end = date_bounds(date_from, date_to)
    return summarize(summary_rows(session, start, end))


@router.get("/inspection-exports", response_class=StreamingResponse)
def export_inspections(
    request: Request,
    status: InspectionStatus | None = None,
    filename: Annotated[str | None, Query(max_length=255)] = None,
    review_pending: bool = False,
    date_from: date | None = None,
    date_to: date | None = None,
):
    start, end = date_bounds(date_from, date_to)
    session_factory = request.app.state.session_factory

    def stream():
        with session_factory() as session:
            rows = export_rows(
                session, start, end, status=status,
                filename=filename.strip() if filename else None, review_pending=review_pending,
            )
            yield from csv_chunks(rows)

    return StreamingResponse(
        stream(), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="visionguard-inspections.csv"'},
    )
