from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.controllers.inspection_reports import router as reports_router
from app.controllers.inspections import router
from app.core.demo import DEMO_DATABASE, demo_enabled, demo_key
from app.db.session import database_url
from app.services.inspection_submission import DemoQuotaExceeded


@asynccontextmanager
async def lifespan(app: FastAPI):
    url = database_url()
    if demo_enabled():
        demo_key()
        if make_url(url).database != DEMO_DATABASE:
            raise RuntimeError(f"Demo mode requires the {DEMO_DATABASE} database.")
    engine = create_engine(url, pool_pre_ping=True)
    app.state.session_factory = sessionmaker(bind=engine)
    try:
        yield
    finally:
        del app.state.session_factory
        engine.dispose()


app = FastAPI(title="VisionGuard AI", lifespan=lifespan)
app.include_router(router)
app.include_router(reports_router)


@app.exception_handler(DemoQuotaExceeded)
async def demo_quota_response(request: Request, error: DemoQuotaExceeded):
    return JSONResponse(status_code=429, content={"detail": f"demo_quota_{error.scope}"})


@app.get("/api/v1/health/ready")
def readiness(request: Request) -> dict[str, str]:
    try:
        with request.app.state.session_factory() as session:
            session.execute(text("SELECT 1"))
    except SQLAlchemyError as error:
        raise HTTPException(status_code=503, detail="Database unavailable.") from error
    return {"status": "ready"}
