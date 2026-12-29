import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from scripts.inspection_backup import backup, compose, restore
from tests.smoke_compose import check


DESTINATION = "visionguard-restore-ci"


def verify(image: Path):
    job, preview = check(image, "http://127.0.0.1:8001", "http://127.0.0.1:8502")
    inspection_id = job["id"]
    target_env = {
        **os.environ,
        "VISIONGUARD_API_PORT": "8002",
        "VISIONGUARD_DASHBOARD_PORT": "8503",
    }
    compose("visionguard", "stop", "dashboard", "api", "worker")

    with TemporaryDirectory() as work:
        directory = Path(work) / "snapshot"
        backup("visionguard", directory)
        compose(DESTINATION, "up", "--no-build", "-d", "--wait", "postgres", env=target_env)
        restore(DESTINATION, directory)
        compose(DESTINATION, "up", "--no-build", "-d", "--wait", "--wait-timeout", "180", env=target_env)

        with httpx.Client(base_url="http://127.0.0.1:8002/api/v1", timeout=15) as api:
            detail = api.get(f"/inspections/{inspection_id}")
            detail.raise_for_status()
            if detail.json() != job:
                raise AssertionError("Restored inspection differs from the original.")
            history = api.get("/inspections")
            history.raise_for_status()
            if not any(item == job for item in history.json()):
                raise AssertionError("Original inspection was not found in restored history.")
            restored_preview = api.get(f"/inspections/{inspection_id}/defect-preview")
            restored_preview.raise_for_status()
            if restored_preview.content != preview:
                raise AssertionError("Restored defect preview differs from the original.")
        print(f"Backup and restore passed: {inspection_id} · detail, history and preview match", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Verify backup and restore in disposable CI Compose projects.")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    verify(args.image)


if __name__ == "__main__":
    main()
