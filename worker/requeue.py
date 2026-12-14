import argparse

from app.repositories.inspections import recoverable_ids
from worker.celery_app import publish_inspection
from worker.tasks import session_factory


def main():
    parser = argparse.ArgumentParser(description="Republish pending inspections and expired worker leases.")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    with session_factory()() as session:
        ids = recoverable_ids(session, args.limit)
    for inspection_id in ids:
        publish_inspection(inspection_id)
    print(f"Published {len(ids)} inspection job(s).")


if __name__ == "__main__":
    main()
