"""Run inside the demo dashboard container to test the private API."""

import os
import sys
from base64 import b64decode
from secrets import token_hex
from time import monotonic, sleep

import httpx


def session():
    return {
        "X-VisionGuard-Demo-Key": os.environ["VISIONGUARD_DEMO_KEY"],
        "X-VisionGuard-Demo-Session": token_hex(32),
    }


def verify(image: bytes):
    owner, other = session(), session()
    photo = ("scratch.jpg", image, "image/jpeg")
    base = os.environ["VISIONGUARD_API_URL"] + "/api/v1"
    with httpx.Client(base_url=base, timeout=15) as api:
        def submit(headers, count):
            return api.post("/inspection-batches", headers=headers, files=[("images", photo)] * count)

        first = submit(owner, 2)
        assert first.status_code == 202, first.text
        batch = first.json()
        job_id = batch["jobs"][0]["id"]
        detail = f"/inspections/{job_id}"
        batch_detail = f"/inspection-batches/{batch['id']}"
        preview = f"{detail}/defect-preview"
        second = api.post("/inspections", headers=other, files={"image": photo})
        assert second.status_code == 202, second.text
        assert api.get(batch_detail, headers=owner).status_code == 200
        assert api.get(detail, headers=owner).status_code == 200
        assert api.get(detail).status_code == 401
        assert api.get(detail, headers={**owner, "X-VisionGuard-Demo-Key": "invalid"}).status_code == 401
        for route in (detail, batch_detail, preview):
            assert api.get(route, headers=other).status_code == 404, route
        allowed = {job["id"] for job in batch["jobs"]}
        assert {job["id"] for job in api.get("/inspections", headers=owner).json()} == allowed
        assert [job["id"] for job in api.get("/inspections", headers=other).json()] == [second.json()["id"]]
        for route in ("/models", "/dashboard/summary", "/inspection-exports", f"{detail}/reviews"):
            assert api.get(route, headers=owner).status_code == 404, route
        review = api.post(f"{detail}/reviews", headers=owner, json={
            "decision": "PASS", "reviewer": "Demo", "reason": "Test", "expected_revision": 0,
        })
        assert review.status_code == 404

        deadline = monotonic() + 60
        while monotonic() < deadline:
            job = api.get(detail, headers=owner).json()
            if job["status"] == "SUCCEEDED":
                break
            assert job["status"] != "FAILED", job
            sleep(0.2)
        else:
            raise AssertionError("Demo inspection did not finish")
        image_response = api.get(preview, headers=owner)
        assert image_response.status_code == 200
        assert image_response.headers["cache-control"] == "private, no-store"

        assert submit(owner, 4).status_code == 413
        oversized = ("large.jpg", b"x" * (5 * 1024 * 1024 + 1), "image/jpeg")
        assert api.post("/inspections", headers=owner, files={"image": oversized}).status_code == 413
        for size in (3, 3, 3, 1):
            result = submit(owner, size)
            assert result.status_code == 202, result.text
        limited = submit(owner, 1)
        assert limited.status_code == 429 and limited.json()["detail"] == "demo_quota_session"
        assert len(api.get("/inspections", headers=owner).json()) == 12

        for _ in range(60):
            result = submit(session(), 1)
            if result.status_code == 429:
                assert result.json()["detail"] == "demo_quota_total"
                break
            assert result.status_code == 202, result.text
        else:
            raise AssertionError("The aggregate limit did not stop new sessions")
    print("Demo API passed: ownership, management routes, limits and preview")


if __name__ == "__main__":
    verify(b64decode(sys.argv[1]))
