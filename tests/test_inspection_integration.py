import os
import socket
import unittest
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024


def wait_for(check, description, timeout=30):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        value = check()
        if value:
            return value
        sleep(0.2)
    raise AssertionError(f"Timed out: {description}")


@unittest.skipUnless(
    os.environ.get("VISIONGUARD_TEST_POSTGRES") and os.environ.get("VISIONGUARD_TEST_REDIS"),
    "Set VISIONGUARD_TEST_POSTGRES and VISIONGUARD_TEST_REDIS for integration tests.",
)
class InspectionIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import httpx
        import uvicorn
        from alembic import command
        from alembic.config import Config
        from celery.contrib.testing.worker import start_worker
        from sqlalchemy import create_engine
        from sqlalchemy.engine import make_url

        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.storage = Path(stack.enter_context(TemporaryDirectory())) / "uploads"
        cls.samples = Path(os.environ.get("VISIONGUARD_TEST_SAMPLES", ROOT / "data/processed/ssda-v1/images/val"))
        onnx = Path(os.environ.get("VISIONGUARD_TEST_ONNX", ROOT / "artifacts/models/apple-classifier.onnx"))
        detector = Path(os.environ.get(
            "VISIONGUARD_TEST_DETECTOR",
            ROOT / "artifacts/detection-experiment/ssda-yolov8n-baseline/train/weights/best.pt",
        ))
        for path in (onnx, detector, cls.samples / "23945062_20211025_222546_146.jpg",
                     cls.samples / "23945062_20211025_204433_658.jpg"):
            if not path.is_file():
                raise FileNotFoundError(f"Integration test input is missing: {path}")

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
        cls.engine = create_engine(url)
        stack.callback(cls.engine.dispose)

        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{listener.getsockname()[1]}"
        stack.enter_context(patch.dict(os.environ, {
            "VISIONGUARD_DATABASE_URL": url.render_as_string(hide_password=False),
            "VISIONGUARD_REDIS_URL": os.environ["VISIONGUARD_TEST_REDIS"],
            "VISIONGUARD_UPLOAD_DIR": str(cls.storage),
            "VISIONGUARD_API_URL": base,
            "VISIONGUARD_CLASSIFIER_BACKEND": "onnx_runtime",
            "VISIONGUARD_ONNX_CHECKPOINT": str(onnx.resolve()),
            "VISIONGUARD_DEFECT_CHECKPOINT": str(detector.resolve()),
            "VISIONGUARD_DEVICE": "cpu",
            "YOLO_CONFIG_DIR": str(cls.storage.parent),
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
        cls.api = stack.enter_context(httpx.Client(base_url=f"{base}/api/v1", timeout=15))
        stack.enter_context(start_worker(celery_app, pool="solo", perform_ping_check=False, shutdown_timeout=30))

    def dashboard(self):
        from streamlit.testing.v1 import AppTest

        dashboard = AppTest.from_file(ROOT / "app/views/inspection_dashboard.py", default_timeout=25).run()
        self.assertFalse(dashboard.exception)
        return dashboard

    def click(self, dashboard, label):
        next(button for button in dashboard.button if button.label == label).click().run()
        self.assertFalse(dashboard.exception)

    def upload(self, dashboard, files):
        dashboard.file_uploader[0].set_value(files)
        self.click(dashboard, "검사 시작")

    def completed(self, route):
        def status():
            response = self.api.get(route)
            response.raise_for_status()
            result = response.json()
            return result if result["status"] not in {"PENDING", "RUNNING"} else None

        result = wait_for(status, route, timeout=90)
        self.assertEqual(result["status"], "SUCCEEDED", result)
        return result

    def snapshot(self):
        with self.engine.connect() as connection:
            counts = tuple(connection.exec_driver_sql(f"SELECT count(*) FROM {table}").scalar_one()
                           for table in ("inspection_jobs", "inspection_batches", "inspection_results"))
        return counts, set(self.storage.rglob("*"))

    def submit_with_publish_failure(self):
        from kombu.exceptions import OperationalError

        path = self.samples / "23945062_20211025_222546_146.jpg"
        with patch("app.services.inspection_submission.publish_inspection",
                   side_effect=OperationalError("simulated broker outage")), self.assertLogs(
                       "app.services.inspection_submission", level="ERROR"
                   ):
            response = self.api.post("/inspections", files={"image": (path.name, path.read_bytes(), "image/jpeg")})
        self.assertEqual(response.status_code, 202, response.text)
        inspection_id = response.json()["id"]
        route = f"/inspections/{inspection_id}"
        self.assertEqual(self.api.get(route).json()["status"], "PENDING")
        self.assertTrue((self.storage / f"{inspection_id}.image").is_file())
        return inspection_id, route

    def requeue(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from worker.requeue import main

        output = StringIO()
        with patch("sys.argv", ["worker.requeue"]), redirect_stdout(output):
            main()
        return output.getvalue()

    def test_recover_publish_failure_and_ignore_duplicate_delivery(self):
        from celery.signals import task_postrun
        from sqlalchemy import text

        from worker.celery_app import INSPECTION_TASK, publish_inspection

        inspection_id, route = self.submit_with_publish_failure()
        handled = []

        def count_delivery(sender=None, args=None, **kwargs):
            if sender.name == INSPECTION_TASK and args and args[0] == inspection_id:
                handled.append(1)

        task_postrun.connect(count_delivery, weak=False)
        try:
            self.assertIn("Published 1 inspection job(s).", self.requeue())
            self.assertEqual(self.completed(route)["attempts"], 1)
            publish_inspection(inspection_id)
            wait_for(lambda: len(handled) == 2, "Celery consumed the duplicate delivery")
        finally:
            task_postrun.disconnect(count_delivery)
        self.assertEqual(self.completed(route)["attempts"], 1)
        with self.engine.connect() as connection:
            count = connection.execute(text(
                "SELECT count(*) FROM inspection_results WHERE inspection_id = :inspection_id"
            ), {"inspection_id": inspection_id}).scalar_one()
        self.assertEqual(count, 1)

    def test_requeue_recovers_only_expired_worker_claim(self):
        from uuid import UUID

        from sqlalchemy import text

        from app.repositories.inspections import claim_inspection
        from worker.tasks import session_factory

        inspection_id, route = self.submit_with_publish_failure()
        with session_factory().begin() as session:
            self.assertEqual(claim_inspection(session, UUID(inspection_id)), 1)
        self.assertEqual(self.api.get(route).json()["status"], "RUNNING")
        self.assertIn("Published 0 inspection job(s).", self.requeue())
        with self.engine.begin() as connection:
            connection.execute(text(
                "UPDATE inspection_jobs SET lease_expires_at = now() - interval '1 second' "
                "WHERE id = :inspection_id"
            ), {"inspection_id": inspection_id})
        self.assertIn("Published 1 inspection job(s).", self.requeue())
        self.assertEqual(self.completed(route)["attempts"], 2)

    def test_transient_inference_error_is_retried(self):
        from worker.tasks import classifier

        _, route = self.submit_with_publish_failure()
        model = classifier()
        predict = model.predict
        calls = []

        def fail_once(image):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("simulated transient inference error")
            return predict(image)

        with patch.object(model, "predict", side_effect=fail_once):
            self.assertIn("Published 1 inspection job(s).", self.requeue())
            recovered = self.completed(route)
        self.assertEqual(len(calls), 2)
        self.assertEqual(recovered["attempts"], 2)
        self.assertIsNone(recovered["error_code"])

    def test_upload_store_and_reopen_detection_results(self):
        from PIL import Image
        from sqlalchemy import text

        samples = (
            ("23945062_20211025_222546_146.jpg", "scratch", "긁힘"),
            ("23945062_20211025_204433_658.jpg", "pest_damage", "해충 피해"),
        )
        dashboard = self.dashboard()
        self.upload(dashboard, [(name, (self.samples / name).read_bytes(), "image/jpeg") for name, _, _ in samples])
        reference = dashboard.query_params["inspection"]
        if isinstance(reference, list):
            reference = reference[0]
        kind, batch_id = reference.split(":")
        self.assertEqual(kind, "inspection-batches")
        batch = self.completed(f"/inspection-batches/{batch_id}")
        self.assertEqual(batch["succeeded"], 2)
        self.assertEqual([job["image_filename"] for job in batch["jobs"]], [sample[0] for sample in samples])
        for job, (_, label, display_label) in zip(batch["jobs"], samples):
            inspection_id = job["id"]
            with self.engine.connect() as connection:
                saved = connection.execute(text(
                    "SELECT label, confidence, classifier_backend, classifier_checkpoint_sha256, defect_detection "
                    "FROM inspection_results WHERE inspection_id = :inspection_id"
                ), {"inspection_id": inspection_id}).mappings().one()
            self.assertIn(saved["label"], {"FreshApple", "RottenApple"})
            self.assertEqual(saved["label"], job["label"])
            self.assertAlmostEqual(saved["confidence"], job["confidence"])
            self.assertEqual(saved["classifier_backend"], "onnx_runtime")
            self.assertEqual(saved["classifier_checkpoint_sha256"], job["classifier_checkpoint_sha256"])
            self.assertEqual(saved["defect_detection"]["defects"], job["defect_detection"]["defects"])
            self.assertIn(label, {defect["label"] for defect in saved["defect_detection"]["defects"]})
            upload = self.storage / f"{inspection_id}.image"
            wait_for(lambda: not upload.exists(), "worker upload cleanup")
            preview = self.api.get(f"/inspections/{inspection_id}/defect-preview")
            preview.raise_for_status()
            with Image.open(BytesIO(preview.content)) as image:
                self.assertEqual(image.format, "JPEG")

            history = self.dashboard()
            history.radio[0].set_value("이력").run()
            chooser = next(widget for widget in history.selectbox if widget.label == "상세 결과를 볼 검사")
            chooser.select(inspection_id).run()
            self.click(history, "검사 상세 열기")
            self.assertTrue(any("ONNX Runtime" in caption.value for caption in history.caption))
            self.assertTrue(history.get("image"))
            self.assertTrue(any(
                "결함 유형" in frame.value.columns and display_label in frame.value["결함 유형"].values
                for frame in history.dataframe
            ))

    def test_invalid_uploads_do_not_create_inspections(self):
        from PIL import Image

        before = self.snapshot()
        buffer = BytesIO()
        with Image.new("RGB", (4, 4)) as image:
            image.save(buffer, format="GIF")
        disguised = ("renamed.png", buffer.getvalue(), "image/png")
        broken = ("broken.jpg", b"\xff\xd8\xff\xe0invalid", "image/jpeg")
        empty = ("empty.png", b"", "image/png")
        large = ("large.jpg", b"x" * (MAX_BYTES + 1), "image/jpeg")
        path = self.samples / "23945062_20211025_222546_146.jpg"
        valid = (path.name, path.read_bytes(), "image/jpeg")
        for part, expected, status in ((broken, "손상된 파일", 400), (disguised, "JPEG 또는 PNG", 400),
                                       (empty, "빈 파일", 400), (large, "10 MiB", 413)):
            with self.subTest(filename=part[0]):
                dashboard = self.dashboard()
                self.upload(dashboard, [part])
                self.assertTrue(any(expected in error.value for error in dashboard.error))
                self.assertNotIn("inspection", dashboard.query_params)
                response = self.api.post("/inspections", files={"image": part})
                self.assertEqual(response.status_code, status, response.text)

        dashboard = self.dashboard()
        self.upload(dashboard, [valid, broken])
        self.assertTrue(any("2번째 이미지 파일" in error.value for error in dashboard.error))
        self.assertNotIn("inspection", dashboard.query_params)
        response = self.api.post("/inspection-batches", files=[("images", valid), ("images", broken)])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"]["file_index"], 1)
        self.assertEqual(self.snapshot(), before)
