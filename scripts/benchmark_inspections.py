import argparse
import json
import os
import platform
from pathlib import Path
from queue import Queue
from random import Random
from statistics import mean, quantiles
from time import monotonic, perf_counter
from uuid import UUID

import torch
from celery.signals import task_postrun
from sqlalchemy import text

from tests.inspection_stack import inspection_stack


LOADS = (1, 10, 100, 500)
SEED = 42


def measure_trial(stack, completions, images, batch_size):
    sent_at = {}
    responses_ms = []
    for offset in range(0, len(images), batch_size):
        chunk = images[offset:offset + batch_size]
        route, field = ("/inspections", "image") if len(images) == 1 else ("/inspection-batches", "images")
        files = [(field, image) for image in chunk]
        started = perf_counter()
        response = stack.api.post(route, files=files)
        responses_ms.append((perf_counter() - started) * 1000)
        response.raise_for_status()
        if response.status_code != 202:
            raise RuntimeError(f"Unexpected HTTP response: {response.status_code}")
        payload = response.json()
        for job in (payload["jobs"] if field == "images" else [payload]):
            sent_at[job["id"]] = started

    if len(sent_at) != len(images):
        raise RuntimeError("The API did not accept the expected number of images.")

    finished_at = {}
    deadline = monotonic() + 600
    while len(finished_at) < len(images):
        started_wait = max(0, deadline - monotonic())
        inspection_id, timestamp = completions.get(timeout=started_wait)
        if inspection_id in sent_at:
            finished_at[inspection_id] = timestamp

    with stack.engine.connect() as connection:
        succeeded = connection.execute(text(
            "SELECT count(*) FROM inspection_jobs JOIN inspection_results ON inspection_id = id "
            "WHERE id = ANY(:ids) AND status = 'SUCCEEDED' AND attempts = 1 "
            "AND classifier_backend = 'onnx_runtime' AND defect_detection IS NOT NULL"
        ), {"ids": [UUID(value) for value in sent_at]}).scalar_one()
    if succeeded != len(images):
        raise RuntimeError(f"Only {succeeded}/{len(images)} images finished successfully on the first attempt.")

    return {
        "images": succeeded,
        "duration_s": max(finished_at.values()) - min(sent_at.values()),
        "api_response_ms": responses_ms,
        "image_completion_ms": [(finished_at[job] - started) * 1000 for job, started in sent_at.items()],
    }


def summarize(trials):
    images = sum(trial["images"] for trial in trials)
    api = [value for trial in trials for value in trial["api_response_ms"]]
    completion = [value for trial in trials for value in trial["image_completion_ms"]]
    return {
        "trials": len(trials),
        "api_requests": len(api),
        "successful_images": images,
        "images_per_second": images / sum(trial["duration_s"] for trial in trials),
        "api_mean_ms": mean(api),
        "api_p95_ms": quantiles(api, n=100, method="inclusive")[94] if len(api) > 1 else api[0],
        "image_completion_p95_ms": (
            quantiles(completion, n=100, method="inclusive")[94] if len(completion) > 1 else completion[0]
        ),
        "duration_s_per_trial": [trial["duration_s"] for trial in trials],
    }


def main():
    parser = argparse.ArgumentParser(description="사과 검사 접수 지연과 검사 처리량을 측정합니다.")
    parser.add_argument("--images", type=Path, required=True, help="JPEG 500장 이상을 포함한 디렉토리")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, nargs=4, default=(10, 10, 2, 2), metavar="N")
    args = parser.parse_args()
    if min(args.trials) < 1:
        parser.error("각 부하의 반복 횟수는 1 이상이어야 합니다.")
    if not all(os.environ.get(key) for key in ("VISIONGUARD_TEST_POSTGRES", "VISIONGUARD_TEST_REDIS")):
        parser.error("테스트 PostgreSQL·Redis 접속 환경 변수를 지정하세요.")
    paths = sorted(path for path in args.images.rglob("*") if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg"))
    if len(paths) < max(LOADS):
        parser.error("서로 다른 JPEG 파일이 500장 이상 필요합니다.")
    Random(SEED).shuffle(paths)
    images = [(path.name, path.read_bytes(), "image/jpeg") for path in paths[:max(LOADS)]]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    completions = Queue()

    def record_completion(sender=None, args=None, **kwargs):
        if sender.name == inspection_task and args:
            completions.put((args[0], perf_counter()))

    results = {size: [] for size in LOADS}
    report = {
        "platform": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "worker_pool": "solo",
        "workers": 1,
        "sample_seed": SEED,
        "sample_files": [path.relative_to(args.images).as_posix() for path in paths[:max(LOADS)]],
        "sample_bytes": [len(image[1]) for image in images],
        "trials": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination, inspection_stack() as stack:
        from app.controllers.inspections import MAX_BATCH_FILES
        from worker.celery_app import INSPECTION_TASK

        inspection_task = INSPECTION_TASK
        task_postrun.connect(record_completion, weak=False)
        try:
            measure_trial(stack, completions, images[:MAX_BATCH_FILES], MAX_BATCH_FILES)
            for size, repetitions in zip(LOADS, args.trials):
                for index in range(repetitions):
                    trial = measure_trial(stack, completions, images[:size], MAX_BATCH_FILES)
                    results[size].append(trial)
                    print(f"{size:>3}장 · {index + 1}/{repetitions}회 · {trial['duration_s']:.2f}초", flush=True)
                report["summary"] = {size: summarize(runs) for size, runs in results.items() if runs}
                destination.seek(0)
                json.dump(report, destination, indent=2)
                destination.truncate()
                destination.flush()
        finally:
            task_postrun.disconnect(record_completion)


if __name__ == "__main__":
    main()
