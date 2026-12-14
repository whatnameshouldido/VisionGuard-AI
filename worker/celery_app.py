import os
from uuid import UUID

from celery import Celery


INSPECTION_TASK = "visionguard.run_inspection"
celery_app = Celery(
    "visionguard",
    broker=os.environ.get("VISIONGUARD_REDIS_URL", "redis://127.0.0.1:6379/0"),
    include=["worker.tasks"],
)
celery_app.conf.update(
    task_default_queue="visionguard.inspections",
    task_serializer="json",
    accept_content=["json"],
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_publish_retry=False,
    worker_prefetch_multiplier=1,
    broker_transport_options={
        "visibility_timeout": 900,
        "socket_connect_timeout": 2,
        "socket_timeout": 3,
    },
)


def publish_inspection(inspection_id: UUID) -> None:
    celery_app.send_task(INSPECTION_TASK, args=[str(inspection_id)])
