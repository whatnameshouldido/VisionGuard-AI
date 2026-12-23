import logging
import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.inspection_storage import defect_preview_path, upload_path
from app.db.session import database_url
from app.models.inspections import InspectionResult, InspectionStatus
from app.repositories.inspections import MAX_ATTEMPTS, claim_inspection, finish_attempt
from app.services.sorting_policy import SORTING_POLICY_VERSION, decide_sorting
from ml.inference.classifier import AppleClassifier, InvalidImageError, read_rgb, resolve_device
from ml.inference.defect_detector import AppleDefectDetector, CONFIDENCE_THRESHOLD, draw_defects
from ml.inference.onnx_classifier import OnnxAppleClassifier
from worker.celery_app import INSPECTION_TASK, celery_app


logger = logging.getLogger(__name__)
DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/training/mobilenet_v3_small_baseline/best.pt"
)
DEFAULT_ONNX = Path(__file__).resolve().parents[1] / "artifacts/models/apple-classifier.onnx"


@lru_cache(maxsize=1)
def session_factory():
    return sessionmaker(bind=create_engine(database_url(), pool_pre_ping=True))


@lru_cache(maxsize=1)
def classifier():
    backend = os.environ.get("VISIONGUARD_CLASSIFIER_BACKEND", "onnx_runtime")
    if backend == "onnx_runtime":
        return OnnxAppleClassifier(Path(os.environ.get("VISIONGUARD_ONNX_CHECKPOINT", str(DEFAULT_ONNX))))
    if backend != "pytorch":
        raise ValueError("VISIONGUARD_CLASSIFIER_BACKEND must be onnx_runtime or pytorch.")
    checkpoint = Path(os.environ.get("VISIONGUARD_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    return AppleClassifier(checkpoint, os.environ.get("VISIONGUARD_DEVICE", "auto"))


@lru_cache(maxsize=1)
def defect_detector(device: str) -> AppleDefectDetector | None:
    checkpoint = os.environ.get("VISIONGUARD_DEFECT_CHECKPOINT")
    return AppleDefectDetector(Path(checkpoint), device) if checkpoint else None


def detect_surface(path: Path, inspection_id: UUID, attempt: int, device: str) -> dict | None:
    detector = defect_detector(device)
    if detector is None:
        return None

    preview_attempt = None
    with read_rgb(path) as image:
        defects = detector.predict(image)
        if defects:
            destination = defect_preview_path(inspection_id, attempt)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with draw_defects(image, defects) as preview:
                target = destination.open("xb")
                try:
                    with target:
                        preview.save(target, format="JPEG", quality=90)
                except OSError:
                    cleanup_upload(destination)
                    raise
            preview_attempt = attempt
    return {
        "checkpoint_sha256": detector.checkpoint_sha256,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "defects": [asdict(defect) for defect in defects],
        "preview_attempt": preview_attempt,
    }


def cleanup_upload(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove completed inspection upload %s", path.name)


@celery_app.task(name=INSPECTION_TASK, bind=True, max_retries=MAX_ATTEMPTS - 1)
def run_inspection(task, job_id: str):
    inspection_id = UUID(job_id)
    with session_factory().begin() as session:
        attempt = claim_inspection(session, inspection_id)

    path = upload_path(inspection_id)
    if attempt is None:
        return
    if attempt == 0:
        cleanup_upload(path)
        return

    prediction = None
    detection = None
    error_code = None
    status = InspectionStatus.SUCCEEDED
    try:
        model = classifier()
        with path.open("rb") as image:
            prediction = model.predict(image)
        if os.environ.get("VISIONGUARD_DEFECT_CHECKPOINT"):
            device = resolve_device(os.environ.get("VISIONGUARD_DEVICE", "auto"))
            detection = detect_surface(path, inspection_id, attempt, device.type)
    except InvalidImageError:
        status, error_code = InspectionStatus.FAILED, "invalid_image"
    except FileNotFoundError:
        status, error_code = InspectionStatus.FAILED, "missing_input_or_checkpoint"
    except (OSError, RuntimeError) as error:
        logger.warning("Inspection %s attempt %d failed: %s", job_id, attempt, error)
        status = InspectionStatus.PENDING if attempt < MAX_ATTEMPTS else InspectionStatus.FAILED
        error_code = "inference_unavailable"
    except Exception:
        logger.exception("Inspection %s failed", job_id)
        status, error_code = InspectionStatus.FAILED, "inference_failed"

    with session_factory().begin() as session:
        accepted = finish_attempt(session, inspection_id, attempt, status, error_code)
        if accepted and status == InspectionStatus.SUCCEEDED:
            session.add(InspectionResult(
                inspection_id=inspection_id,
                label=prediction.label,
                confidence=prediction.confidence,
                scores=prediction.scores,
                architecture=prediction.architecture,
                classifier_checkpoint_sha256=model.checkpoint_sha256,
                classifier_backend=model.backend,
                inference_ms=prediction.inference_ms,
                sorting_decision=decide_sorting(prediction.label, prediction.confidence),
                sorting_policy_version=SORTING_POLICY_VERSION,
                defect_detection=detection,
            ))
    if not accepted:
        if detection and detection["preview_attempt"] is not None:
            cleanup_upload(defect_preview_path(inspection_id, attempt))
        return
    if status == InspectionStatus.PENDING:
        raise task.retry(countdown=2 ** attempt)
    cleanup_upload(path)
