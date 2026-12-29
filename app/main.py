from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.controllers.inspection_reports import router as reports_router
from app.controllers.inspections import router
from app.db.session import database_url


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = create_engine(database_url(), pool_pre_ping=True)
    app.state.session_factory = sessionmaker(bind=engine)
    try:
        yield
    finally:
        del app.state.session_factory
        engine.dispose()


app = FastAPI(title="VisionGuard AI", lifespan=lifespan)
app.include_router(router)
app.include_router(reports_router)


@app.get("/api/v1/health/ready")
def readiness(request: Request) -> dict[str, str]:
    try:
        with request.app.state.session_factory() as session:
            session.execute(text("SELECT 1"))
    except SQLAlchemyError as error:
        raise HTTPException(status_code=503, detail="Database unavailable.") from error
    return {"status": "ready"}
