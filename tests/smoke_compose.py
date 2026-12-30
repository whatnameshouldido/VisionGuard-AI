import argparse
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep

import httpx
from PIL import Image


def check(path: Path, api_url: str, dashboard_url: str, expected_defect: str = "scratch"):
    with httpx.Client(base_url=f"{api_url.rstrip('/')}/api/v1", timeout=15) as api:
        api.get("/health/ready").raise_for_status()
        httpx.get(f"{dashboard_url.rstrip('/')}/_stcore/health", timeout=15).raise_for_status()
        queued = api.post("/inspections", files={"image": (path.name, path.read_bytes(), "image/jpeg")})
        if queued.status_code != 202:
            raise RuntimeError(f"Expected 202, got {queued.status_code}: {queued.text}")

        route = f"/inspections/{queued.json()['id']}"
        deadline = monotonic() + 90
        while monotonic() < deadline:
            response = api.get(route)
            response.raise_for_status()
            job = response.json()
            if job["status"] in {"SUCCEEDED", "FAILED"}:
                break
            sleep(0.5)
        else:
            raise RuntimeError("Inspection did not finish within 90 seconds.")

        if (
            job["status"] != "SUCCEEDED"
            or job["classifier_backend"] != "onnx_runtime"
            or job["label"] != "FreshApple"
            or not job["defect_detection"]
            or expected_defect not in {defect["label"] for defect in job["defect_detection"]["defects"]}
        ):
            raise RuntimeError(f"Unexpected inspection result: {job}")
        preview = api.get(f"{route}/defect-preview")
        preview.raise_for_status()
        with Image.open(BytesIO(preview.content)) as image:
            if image.format != "JPEG":
                raise RuntimeError("Defect preview is not a JPEG.")
            image.verify()
        print(f"Compose smoke test passed: {job['id']} · ONNX Runtime · {expected_defect} preview")
        return job, preview.content


def main():
    parser = argparse.ArgumentParser(description="Verify a running Compose stack with generated model fixtures.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8502")
    parser.add_argument("--expected-defect", default="scratch", choices=("scratch", "pest_damage"))
    args = parser.parse_args()
    check(args.image, args.api_url, args.dashboard_url, args.expected_defect)


if __name__ == "__main__":
    main()
