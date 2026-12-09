import os

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


def database_url() -> str:
    url = os.environ.get("VISIONGUARD_DATABASE_URL")
    if not url:
        raise RuntimeError("Set VISIONGUARD_DATABASE_URL to a PostgreSQL connection URL.")
    return url
