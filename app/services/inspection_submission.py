import logging
from datetime import timedelta
from typing import BinaryIO

from kombu.exceptions import OperationalError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.inspection_storage import store_upload, upload_path
from app.core.demo import DEMO_SESSION_IMAGES_PER_HOUR, DEMO_TOTAL_IMAGES_PER_MINUTE
from app.models.inspections import InspectionBatch, InspectionJob
from worker.celery_app import publish_inspection


logger = logging.getLogger(__name__)


class DemoQuotaExceeded(Exception):
    def __init__(self, scope: str):
        self.scope = scope


def enforce_demo_quota(session: Session, owner: str, incoming: int):
    # Serialize quota checks and inserts across API processes in this database.
    session.execute(select(func.pg_advisory_xact_lock(718229)))
    minute = session.scalar(select(func.count()).select_from(InspectionJob).where(
        InspectionJob.created_at >= func.clock_timestamp() - timedelta(minutes=1)
    ))
    hour = session.scalar(select(func.count()).select_from(InspectionJob).where(
        InspectionJob.demo_session_digest == owner,
        InspectionJob.created_at >= func.clock_timestamp() - timedelta(hours=1),
    ))
    if hour + incoming > DEMO_SESSION_IMAGES_PER_HOUR:
        raise DemoQuotaExceeded("session")
    if minute + incoming > DEMO_TOTAL_IMAGES_PER_MINUTE:
        raise DemoQuotaExceeded("total")


def submit_inspections(
    session: Session,
    uploads: list[tuple[InspectionJob, BinaryIO]],
    *,
    batch: InspectionBatch | None = None,
    owner: str | None = None,
) -> None:
    stored_ids = []
    with session.begin():
        if owner is not None:
            enforce_demo_quota(session, owner, len(uploads))
        if batch is not None:
            session.add(batch)
            session.flush()
        session.add_all(job for job, _ in uploads)
        session.flush()
        try:
            for job, source in uploads:
                store_upload(job.id, source)
                stored_ids.append(job.id)
        except OSError:
            for inspection_id in stored_ids:
                try:
                    upload_path(inspection_id).unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove rolled-back upload %s", inspection_id)
            raise

    for inspection_id in stored_ids:
        try:
            publish_inspection(inspection_id)
        except OperationalError:
            logger.exception("Inspection %s stored but could not be published", inspection_id)
