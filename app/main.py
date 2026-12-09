import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.controllers.inspections import router
from app.db.session import database_url
from ml.inference.classifier import AppleClassifier


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/training/mobilenet_v3_small_baseline/best.pt"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    url = database_url()
    checkpoint = Path(os.environ.get("VISIONGUARD_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Set VISIONGUARD_CHECKPOINT.")
    device = os.environ.get("VISIONGUARD_DEVICE", "auto")
    classifier = AppleClassifier(checkpoint, device)
    engine = create_engine(url, pool_pre_ping=True)
    app.state.classifier = classifier
    app.state.session_factory = sessionmaker(bind=engine)
    try:
        yield
    finally:
        del app.state.classifier
        del app.state.session_factory
        engine.dispose()


app = FastAPI(title="VisionGuard AI", lifespan=lifespan)
app.include_router(router)
