from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import create_engine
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
