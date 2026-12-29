import os
from datetime import date
from secrets import token_hex
from typing import BinaryIO
from uuid import UUID

import httpx

from app.core.demo import demo_enabled, demo_key

class InspectionAPIError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def request_api(method: str, path: str, **kwargs) -> httpx.Response:
    base_url = os.environ.get("VISIONGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")
    if demo_enabled():
        import streamlit as st

        if "inspection_demo_session" not in st.session_state:
            st.session_state.inspection_demo_session = token_hex(32)
        kwargs["headers"] = {
            "X-VisionGuard-Demo-Key": demo_key(),
            "X-VisionGuard-Demo-Session": st.session_state.inspection_demo_session,
        }
    try:
        response = httpx.request(
            method, f"{base_url}/api/v1/{path}", timeout=httpx.Timeout(30, connect=3), **kwargs
        )
    except httpx.RequestError as error:
        raise InspectionAPIError("검사 서버에 연결할 수 없습니다. 잠시 후 다시 확인해 주세요.") from error

    if response.is_error:
        detail = None
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            pass
        if response.status_code == 404:
            message = "해당 검사 ID를 찾을 수 없습니다."
        elif response.status_code == 413:
            message = (
                "데모 업로드의 파일 수, 용량 또는 이미지 크기 제한을 초과했습니다."
                if demo_enabled() else "파일 크기 제한을 초과했습니다."
            )
        elif response.status_code == 429:
            message = (
                "이 세션의 시간당 업로드 한도에 도달했습니다."
                if detail == "demo_quota_session"
                else "현재 데모 접수량이 많습니다. 잠시 뒤 다시 시도해 주세요."
            )
        elif isinstance(detail, dict) and isinstance(detail.get("file_index"), int):
            message = f"{detail['file_index'] + 1}번째 이미지 파일을 확인해 주세요."
        elif "files" in kwargs and response.status_code in (400, 422):
            message = "비어 있거나 손상된 파일이 있는지, JPEG 또는 PNG 형식인지 확인해 주세요."
        else:
            message = f"검사 서버가 요청을 처리하지 못했습니다 ({response.status_code})."
        raise InspectionAPIError(message, status_code=response.status_code)
    return response


def request_json(method: str, path: str, *, expected_type: type = dict, **kwargs) -> dict | list:
    response = request_api(method, path, **kwargs)
    try:
        payload = response.json()
    except ValueError as error:
        raise InspectionAPIError("검사 서버의 응답을 읽을 수 없습니다.") from error
    if not isinstance(payload, expected_type):
        raise InspectionAPIError("검사 서버의 응답 형식이 올바르지 않습니다.")
    return payload


def submit_images(images: list[tuple[str, BinaryIO, str]]) -> tuple[str, UUID]:
    kind, field = ("inspection-batches", "images") if len(images) > 1 else ("inspections", "image")
    for _, stream, _ in images:
        stream.seek(0)
    payload = request_json("POST", kind, files=[(field, image) for image in images])
    try:
        return kind, UUID(payload["id"])
    except (KeyError, ValueError, TypeError, AttributeError) as error:
        raise InspectionAPIError("검사 ID가 반환되지 않았습니다.") from error


def inspection_status(kind: str, inspection_id: UUID) -> dict:
    return request_json("GET", f"{kind}/{inspection_id}")


def inspection_defect_preview(inspection_id: str) -> bytes:
    response = request_api("GET", f"inspections/{inspection_id}/defect-preview")
    if not response.headers.get("Content-Type", "").startswith("image/jpeg"):
        raise InspectionAPIError("결함 미리보기 이미지를 읽을 수 없습니다.")
    return response.content


def inspection_history(
    limit: int, offset: int, status: str | None, filename: str, review_pending: bool = False
) -> list[dict]:
    params = {"limit": limit, "offset": offset}
    if status:
        params["status"] = status
    if filename:
        params["filename"] = filename
    if review_pending:
        params["review_pending"] = "true"
    return request_json("GET", "inspections", expected_type=list, params=params)


def inspection_reviews(inspection_id: str) -> list[dict]:
    return request_json("GET", f"inspections/{inspection_id}/reviews", expected_type=list)


def submit_review(
    inspection_id: str, decision: str, reviewer: str, reason: str, expected_revision: int
) -> dict:
    return request_json(
        "POST", f"inspections/{inspection_id}/reviews",
        json={
            "decision": decision,
            "reviewer": reviewer,
            "reason": reason,
            "expected_revision": expected_revision,
        },
    )


def inspection_summary(date_from: date, date_to: date) -> dict:
    return request_json(
        "GET", "dashboard/summary",
        params={"date_from": date_from.isoformat(), "date_to": date_to.isoformat()},
    )


def download_inspections(params: dict) -> bytes:
    response = request_api("GET", "inspection-exports", params=params)
    if not response.headers.get("Content-Type", "").startswith("text/csv"):
        raise InspectionAPIError("검사 서버가 CSV 파일을 반환하지 않았습니다.")
    return response.content
