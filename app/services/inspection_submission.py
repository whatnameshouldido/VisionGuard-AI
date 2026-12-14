import logging
from typing import BinaryIO

from kombu.exceptions import OperationalError
from sqlalchemy.orm import Session

from app.core.inspection_storage import store_upload, upload_path
from app.models.inspections import InspectionBatch, InspectionJob
from worker.celery_app import publish_inspection


logger = logging.getLogger(__name__)


def submit_inspections(
    session: Session,
    uploads: list[tuple[InspectionJob, BinaryIO]],
    *,
    batch: InspectionBatch | None = None,
) -> None:
    stored_ids = []
    with session.begin():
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
