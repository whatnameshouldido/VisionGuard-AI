from alembic import context
from sqlalchemy import create_engine, pool

from app.db.session import database_url
from app.models.inspections import InspectionJob


target_metadata = InspectionJob.metadata


def run_migrations():
    url = database_url()
    if context.is_offline_mode():
        context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = create_engine(url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=target_metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
