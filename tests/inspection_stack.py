import os
import socket
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]


def wait_for(check, description, timeout=30):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        value = check()
        if value:
            return value
        sleep(0.2)
    raise AssertionError(f"Timed out: {description}")


@contextmanager
def inspection_stack():
    import httpx
    import uvicorn
    from alembic import command
    from alembic.config import Config
    from celery.contrib.testing.worker import start_worker
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    with ExitStack() as stack:
        storage = Path(stack.enter_context(TemporaryDirectory())) / "uploads"
        onnx = Path(os.environ.get("VISIONGUARD_TEST_ONNX", ROOT / "artifacts/models/apple-classifier.onnx"))
        detector = Path(os.environ.get(
            "VISIONGUARD_TEST_DETECTOR",
            ROOT / "artifacts/detection-experiment/ssda-yolov8n-baseline/train/weights/best.pt",
        ))

        for path in (onnx, detector):
            if not path.is_file():
                raise FileNotFoundError(f"Inspection model is missing: {path}")

        suffix = uuid4().hex
        database = f"visionguard_test_{suffix}"
        admin_url = make_url(os.environ["VISIONGUARD_TEST_POSTGRES"])
        admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
        stack.callback(admin.dispose)

        def admin_sql(sql):
            with admin.connect() as connection:
                connection.exec_driver_sql(sql)

        admin_sql(f"CREATE DATABASE {database}")
        stack.callback(admin_sql, f"DROP DATABASE {database} WITH (FORCE)")
        url = admin_url.set(database=database)
        engine = create_engine(url)
        stack.callback(engine.dispose)

        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{listener.getsockname()[1]}"
        stack.enter_context(patch.dict(os.environ, {
            "VISIONGUARD_DATABASE_URL": url.render_as_string(hide_password=False),
            "VISIONGUARD_REDIS_URL": os.environ["VISIONGUARD_TEST_REDIS"],
            "VISIONGUARD_UPLOAD_DIR": str(storage),
            "VISIONGUARD_API_URL": base,
            "VISIONGUARD_CLASSIFIER_BACKEND": "onnx_runtime",
            "VISIONGUARD_ONNX_CHECKPOINT": str(onnx.resolve()),
            "VISIONGUARD_DEFECT_CHECKPOINT": str(detector.resolve()),
            "VISIONGUARD_DEVICE": "cpu",
            "YOLO_CONFIG_DIR": str(storage.parent),
            "YOLO_OFFLINE": "true",
        }))

        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
        from app.main import app
        from worker.celery_app import celery_app
        from worker.tasks import classifier, defect_detector, session_factory

        queue = f"visionguard.test.{suffix}"
        celery_app.conf.task_default_queue = queue
        stack.callback(setattr, celery_app.conf, "task_default_queue", "visionguard.inspections")
        stack.callback(classifier.cache_clear)
        stack.callback(defect_detector.cache_clear)

        def clear_session():
            session_factory().kw["bind"].dispose()
            session_factory.cache_clear()

        stack.callback(clear_session)
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()

        def stop_server():
            server.should_exit = True
            thread.join(10)

        stack.callback(stop_server)
        wait_for(lambda: server.started, "FastAPI startup")
        api = stack.enter_context(httpx.Client(base_url=f"{base}/api/v1", timeout=15))
        stack.enter_context(start_worker(celery_app, pool="solo", perform_ping_check=False, shutdown_timeout=30))

        yield SimpleNamespace(api=api, engine=engine, storage=storage)
