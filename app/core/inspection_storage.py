import os
from pathlib import Path
from shutil import copyfileobj
from typing import BinaryIO
from uuid import UUID


DEFAULT_UPLOAD_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "inspection_uploads"


def upload_path(inspection_id: UUID) -> Path:
    directory = Path(os.environ.get("VISIONGUARD_UPLOAD_DIR", str(DEFAULT_UPLOAD_DIR)))
    return directory / f"{inspection_id}.image"


def defect_preview_path(inspection_id: UUID, attempt: int) -> Path:
    return upload_path(inspection_id).parent / "defect_previews" / f"{inspection_id}-{attempt}.jpg"


def store_upload(inspection_id: UUID, source: BinaryIO) -> None:
    path = upload_path(inspection_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    source.seek(0)
    target = path.open("xb")
    try:
        with target:
            copyfileobj(source, target)
    except OSError:
        path.unlink(missing_ok=True)
        raise
