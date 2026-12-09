import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.controllers.inspections import router
from ml.inference.classifier import AppleClassifier


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/training/mobilenet_v3_small_baseline/best.pt"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    checkpoint = Path(os.environ.get("VISIONGUARD_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Set VISIONGUARD_CHECKPOINT.")
    device = os.environ.get("VISIONGUARD_DEVICE", "auto")
    app.state.classifier = AppleClassifier(checkpoint, device)
    try:
        yield
    finally:
        del app.state.classifier


app = FastAPI(title="VisionGuard AI", lifespan=lifespan)
app.include_router(router)
