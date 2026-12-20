import csv
from collections import Counter
from io import StringIO
from zoneinfo import ZoneInfo

from app.models.inspections import InspectionStatus
from app.services.sorting_policy import SortingDecision


KST = ZoneInfo("Asia/Seoul")
CSV_COLUMNS = (
    "inspection_id", "batch_id", "created_at_kst", "image_filename", "image_size_bytes",
    "status", "attempts", "error_code", "label", "confidence", "architecture", "inference_ms",
    "sorting_decision", "sorting_policy_version", "final_decision", "review_revision",
    "reviewer", "review_reason", "reviewed_at_kst",
)


def summarize(rows):
    statuses = Counter({key.value: 0 for key in InspectionStatus})
    sorting = Counter({key.value: 0 for key in SortingDecision})
    sorting["UNAPPLIED"] = 0
    reviews = Counter({"PASS": 0, "REJECT": 0, "PENDING": 0})
    daily = Counter()
    for day, status, decision, review, count in rows:
        statuses[status] += count
        daily[day] += count
        if status == InspectionStatus.SUCCEEDED:
            sorting[decision or "UNAPPLIED"] += count
            if decision == SortingDecision.REVIEW_REQUIRED:
                reviews[review or "PENDING"] += count
    return {
        "total": sum(statuses.values()),
        "statuses": statuses,
        "sorting": sorting,
        "reviews": reviews,
        "daily": [{"date": day, "total": daily[day]} for day in sorted(daily)],
    }


def spreadsheet_text(value):
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        return "'" + value
    return value


def csv_chunks(rows):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    yield b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")
    for job, result, review in rows:
        buffer.seek(0)
        buffer.truncate()
        values = (
            str(job.id), str(job.batch_id) if job.batch_id else None,
            job.created_at.astimezone(KST).isoformat(), job.image_filename, job.image_size_bytes,
            job.status, job.attempts, job.error_code,
            result.label if result else None,
            result.confidence if result else None,
            result.architecture if result else None,
            result.inference_ms if result else None,
            result.sorting_decision if result else None,
            result.sorting_policy_version if result else None,
            review.decision if review else None,
            review.revision if review else None,
            review.reviewer if review else None,
            review.reason if review else None,
            review.created_at.astimezone(KST).isoformat() if review else None,
        )
        writer.writerow(spreadsheet_text(value) for value in values)
        yield buffer.getvalue().encode("utf-8")
