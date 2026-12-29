from base64 import b64encode
from datetime import datetime, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

import streamlit as st

from app.core.demo import DEMO_FILE_MIB, DEMO_MAX_FILES, DEMO_SESSION_IMAGES_PER_HOUR, demo_enabled
from app.views.inspection_api import (
    InspectionAPIError, download_inspections, inspection_defect_preview, inspection_history, inspection_reviews,
    inspection_status, inspection_summary, submit_images, submit_review,
)


MAX_FILES = 10
MAX_FILE_BYTES = 10 * 1024 * 1024
HISTORY_PAGE_SIZE = 20
KST = ZoneInfo("Asia/Seoul")
TERMINAL = {"SUCCEEDED", "PARTIAL_FAILURE", "FAILED"}
STATUS_LABELS = {
    "PENDING": "대기 중",
    "RUNNING": "검사 중",
    "SUCCEEDED": "검사 완료",
    "PARTIAL_FAILURE": "일부 실패",
    "FAILED": "검사 실패",
}
LABELS = {"FreshApple": "정상", "RottenApple": "부패 의심"}
CLASSIFIER_BACKENDS = {"onnx_runtime": "ONNX Runtime", "pytorch": "PyTorch"}
DEFECT_LABELS = {"scratch": "긁힘", "pest_damage": "해충 피해"}
SORTING_LABELS = {
    "PASS_CANDIDATE": "통과 후보",
    "REVIEW_REQUIRED": "재검토",
    "REJECT_CANDIDATE": "제외 후보",
}
REVIEW_LABELS = {"PASS": "통과", "REJECT": "제외"}
ERROR_LABELS = {
    "invalid_image": "이미지를 읽을 수 없습니다.",
    "missing_input_or_checkpoint": "이미지 또는 모델 파일을 찾을 수 없습니다.",
    "inference_unavailable": "모델 추론 중 오류가 발생했습니다.",
    "inference_failed": "모델 추론에 실패했습니다.",
    "attempts_exhausted": "최대 시도 횟수에 도달했습니다.",
}


def show_upload():
    max_files = DEMO_MAX_FILES if demo_enabled() else MAX_FILES
    max_file_mib = DEMO_FILE_MIB if demo_enabled() else MAX_FILE_BYTES // (1024 * 1024)
    st.header("이미지 업로드")
    with st.form("inspection_upload"):
        images = st.file_uploader(
            "사과 사진 선택",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            max_upload_size=max_file_mib,
            help=f"한 번에 최대 {max_files}장, 파일당 {max_file_mib} MiB까지 올릴 수 있습니다.",
        )
        submitted = st.form_submit_button("검사 시작", type="primary")
    if not submitted:
        return
    if not 1 <= len(images) <= max_files:
        st.error(f"이미지를 1장 이상, 최대 {max_files}장 선택해 주세요.")
        return
    if any(not 0 < image.size <= max_file_mib * 1024 * 1024 for image in images):
        st.error(f"빈 파일과 {max_file_mib} MiB를 초과하는 파일은 접수할 수 없습니다.")
        return
    try:
        with st.spinner("검사를 접수하는 중입니다."):
            kind, inspection_id = submit_images([
                (image.name, image, image.type or "application/octet-stream") for image in images
            ])
    except InspectionAPIError as error:
        st.error(str(error))
        return
    st.query_params.inspection = f"{kind}:{inspection_id}"


def sorting_label(job: dict) -> str:
    decision = job.get("sorting_decision")
    if decision:
        return SORTING_LABELS.get(decision, decision)
    return "미적용" if job["status"] == "SUCCEEDED" else "—"


def show_results(payload: dict, kind: str):
    status = payload["status"]
    if kind == "inspection-batches":
        jobs, total = payload["jobs"], payload["total"]
        counts = [payload[key] for key in ("pending", "running", "succeeded", "failed")]
    else:
        jobs, total = [payload], 1
        counts = [int(status == value) for value in ("PENDING", "RUNNING", "SUCCEEDED", "FAILED")]
    completed = counts[2] + counts[3]

    st.progress(completed / total, text=f"{STATUS_LABELS[status]} · {completed}/{total}장 처리")
    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        ("대기", "실행", "성공", "실패"),
        counts,
    ):
        column.metric(label, value)

    st.subheader("파일별 결과")
    st.dataframe([
        {
            "파일명": job["image_filename"],
            "상태": STATUS_LABELS[job["status"]],
            "모델 예측": LABELS.get(job.get("label"), job.get("label")) or "—",
            "모델 점수": f"{job['confidence']:.1%}" if job.get("confidence") is not None else "—",
            "자동 선별": sorting_label(job),
            "정책 버전": job.get("sorting_policy_version") or "—",
            "안내": ERROR_LABELS.get(job.get("error_code"), "") or "—",
        }
        for job in jobs
    ], hide_index=True, width="stretch")
    if kind == "inspections":
        st.caption(f"접수 시각 · {format_created_at(payload['created_at'])} KST")
        if payload.get("architecture"):
            backend = CLASSIFIER_BACKENDS.get(payload.get("classifier_backend"))
            runtime = f" ({backend})" if backend else ""
            st.caption(
                f"모델 · {payload['architecture']}{runtime} / 추론 {payload['inference_ms']:.1f} ms / "
                f"{payload['attempts']}회 시도"
            )
            show_checkpoint("분류 가중치", payload.get("classifier_checkpoint_sha256"))


def format_created_at(value: str) -> str:
    return datetime.fromisoformat(value).astimezone(KST).strftime("%Y-%m-%d %H:%M:%S")


def show_checkpoint(label: str, checkpoint_sha256: str | None):
    if checkpoint_sha256:
        with st.expander(f"{label} · {checkpoint_sha256[:12]}"):
            st.code(checkpoint_sha256, language=None)
    else:
        st.caption(f"{label} 버전 기록 없음")


def show_defects(job: dict):
    st.subheader("표면 결함 탐지")
    detection = job.get("defect_detection")
    if detection is None:
        st.info("결함 탐지를 실행하지 않은 검사입니다.")
        return

    st.caption(f"YOLOv8n · 탐지 점수 기준 {detection['confidence_threshold']:.0%}")
    show_checkpoint("탐지 가중치", detection["checkpoint_sha256"])
    defects = detection["defects"]
    if not defects:
        st.info("기준 점수 이상으로 탐지된 결함이 없습니다.")
        return

    if detection["preview_available"]:
        try:
            preview = inspection_defect_preview(job["id"])
        except InspectionAPIError:
            st.warning("결함 위치 이미지를 불러오지 못했습니다.")
        else:
            caption = "파란색 상자 · 긁힘 / 주황색 상자 · 해충 피해"
            if demo_enabled():
                data = b64encode(preview).decode("ascii")
                st.html(f'<img src="data:image/jpeg;base64,{data}" alt="결함 위치" style="max-width:100%">')
                st.caption(caption)
            else:
                st.image(preview, caption=caption, width="content")
    st.dataframe([
        {
            "상자 번호": number,
            "결함 유형": DEFECT_LABELS[defect["label"]],
            "탐지 점수": f"{defect['confidence']:.1%}",
        }
        for number, defect in enumerate(defects, start=1)
    ], hide_index=True, width="stretch")


def open_history_inspection(inspection_id: str):
    st.query_params.inspection = f"inspections:{UUID(inspection_id)}"
    st.session_state.dashboard_view = "검사"


def save_review(inspection_id: str, revision: int):
    reviewer = st.session_state[f"reviewer_{inspection_id}"].strip()
    reason = st.session_state[f"review_reason_{inspection_id}"].strip()
    decision = st.session_state[f"review_decision_{inspection_id}"]
    feedback_key = f"review_feedback_{inspection_id}"
    if not decision or not reviewer or not reason:
        st.session_state[feedback_key] = (False, "최종 판정, 담당자 이름, 사유를 모두 입력해 주세요.")
        return
    try:
        submit_review(
            inspection_id, decision, reviewer, reason, revision,
        )
    except InspectionAPIError as error:
        message = (
            "다른 검토 기록이 추가됐습니다. 최신 결정을 확인하고 다시 저장해 주세요."
            if error.status_code == 409 else str(error)
        )
        st.session_state[feedback_key] = (False, message)
    else:
        st.session_state[feedback_key] = (True, "검토 결정을 저장했습니다.")


def show_review(inspection_id: str):
    st.subheader("담당자 재검토")
    feedback = st.session_state.pop(f"review_feedback_{inspection_id}", None)
    if feedback:
        saved, message = feedback
        (st.success if saved else st.error)(message)
    try:
        reviews = inspection_reviews(inspection_id)
    except InspectionAPIError as error:
        st.warning(str(error))
        return

    latest = reviews[0] if reviews else None
    if latest:
        st.write(f"**현재 최종 판정 · {REVIEW_LABELS[latest['decision']]}**")
        st.dataframe([
            {
                "수정 번호": review["revision"],
                "판정": REVIEW_LABELS[review["decision"]],
                "담당자": review["reviewer"],
                "사유": review["reason"],
                "검토 시각 (KST)": format_created_at(review["created_at"]),
            }
            for review in reviews
        ], hide_index=True, width="stretch")

    with st.form(f"review_form_{inspection_id}"):
        st.selectbox(
            "최종 판정", list(REVIEW_LABELS), index=None,
            format_func=REVIEW_LABELS.__getitem__, key=f"review_decision_{inspection_id}",
        )
        st.text_input("담당자 이름", max_chars=80, key=f"reviewer_{inspection_id}")
        st.text_area("판정 사유", max_chars=1000, key=f"review_reason_{inspection_id}")
        st.form_submit_button(
            "수정 기록 저장" if latest else "검토 결정 저장",
            on_click=save_review,
            args=(inspection_id, latest["revision"] if latest else 0),
        )


def show_history():
    st.header("검사 이력")
    status, filename, review_pending = st.session_state.get("history_query", (None, "", False))
    st.session_state.setdefault("history_filter_filename", filename)
    st.session_state.setdefault("history_filter_status", status)
    st.session_state.setdefault("history_filter_review_pending", review_pending)
    with st.form("history_search_form"):
        draft_filename = st.text_input("파일명 검색", max_chars=255, key="history_filter_filename")
        draft_status = st.selectbox(
            "검사 상태",
            (None, "PENDING", "RUNNING", "SUCCEEDED", "FAILED"),
            format_func=lambda value: STATUS_LABELS.get(value, "전체"),
            key="history_filter_status",
        )
        draft_review_pending = (
            False if demo_enabled() else st.checkbox("재검토 대기만 보기", key="history_filter_review_pending")
        )
        if st.form_submit_button("검색", type="primary"):
            status, filename = draft_status, draft_filename.strip()
            review_pending = draft_review_pending
            st.session_state.history_query = (status, filename, review_pending)
            st.session_state.history_offset = 0

    offset = st.session_state.get("history_offset", 0)
    try:
        records = inspection_history(HISTORY_PAGE_SIZE + 1, offset, status, filename, review_pending)
    except InspectionAPIError as error:
        st.error(str(error))
        if st.button("이력 다시 조회"):
            st.rerun()
        return

    jobs = records[:HISTORY_PAGE_SIZE]
    if jobs:
        st.dataframe([
            {
                "접수 시각 (KST)": format_created_at(job["created_at"]),
                "파일명": job["image_filename"],
                "상태": STATUS_LABELS[job["status"]],
                "모델 예측": LABELS.get(job.get("label"), job.get("label")) or "—",
                "자동 선별": sorting_label(job),
            }
            for job in jobs
        ], hide_index=True, width="stretch")
        options = {job["id"]: f"{job['image_filename']} · {job['id'][:8]}" for job in jobs}
        selected = st.selectbox(
            "상세 결과를 볼 검사", list(options), index=None, format_func=options.__getitem__
        )
        if selected:
            st.button("검사 상세 열기", on_click=open_history_inspection, args=(selected,))
    else:
        st.info("조건에 맞는 검사 이력이 없습니다.")

    previous, page, following = st.columns(3)
    if previous.button("이전", disabled=offset == 0):
        st.session_state.history_offset = offset - HISTORY_PAGE_SIZE
        st.rerun()
    page.caption(f"{offset // HISTORY_PAGE_SIZE + 1}페이지")
    if following.button("다음", disabled=len(records) <= HISTORY_PAGE_SIZE):
        st.session_state.history_offset = offset + HISTORY_PAGE_SIZE
        st.rerun()
    params = {"review_pending": "true"} if review_pending else {}
    if status:
        params["status"] = status
    if filename:
        params["filename"] = filename
    if not demo_enabled():
        show_csv_download("history", params)


def show_csv_download(view: str, params: dict):
    cache_key = f"{view}_csv"
    prepared = st.session_state.get(cache_key)
    if prepared and prepared[0] != params:
        st.session_state.pop(cache_key)
        prepared = None
    if st.button("CSV 준비", key=f"{view}_prepare_csv"):
        try:
            with st.spinner("조회 조건에 맞는 기록을 모으는 중입니다."):
                prepared = (params, download_inspections(params))
        except InspectionAPIError as error:
            st.error(str(error))
            return
        st.session_state[cache_key] = prepared
    if prepared:
        st.download_button(
            "CSV 내려받기", data=prepared[1], file_name="visionguard-inspections.csv",
            mime="text/csv", key=f"{view}_download_csv", on_click="ignore",
        )


def show_statistics():
    st.header("검사 통계")
    today = datetime.now(KST).date()
    start, end = st.session_state.get("statistics_period", (today - timedelta(days=29), today))
    with st.form("statistics_period_form"):
        left, right = st.columns(2)
        new_start = left.date_input("시작일 (KST)", value=start)
        new_end = right.date_input("종료일 (KST)", value=end)
        if st.form_submit_button("조회", type="primary"):
            if new_start > new_end:
                st.error("시작일을 종료일과 같거나 이전으로 선택해 주세요.")
                return
            start, end = new_start, new_end
            st.session_state.statistics_period = (start, end)

    try:
        summary = inspection_summary(start, end)
    except InspectionAPIError as error:
        st.error(str(error))
        return

    statuses = summary["statuses"]
    labels = ("전체 접수", "대기", "실행", "성공", "실패")
    counts = (summary["total"], *(statuses[key] for key in ("PENDING", "RUNNING", "SUCCEEDED", "FAILED")))
    for column, label, count in zip(st.columns(5), labels, counts):
        column.metric(label, count)
    if not summary["total"]:
        st.info("선택한 기간에 접수된 검사가 없습니다.")
    else:
        st.subheader("일별 접수 건수")
        st.bar_chart(
            [{"접수일": row["date"], "건수": row["total"]} for row in summary["daily"]],
            x="접수일", y="건수",
        )
        left, right = st.columns(2)
        sorting_labels = {**SORTING_LABELS, "UNAPPLIED": "미적용"}
        left.subheader("자동 선별")
        left.table([
            {"선별 결과": label, "건수": summary["sorting"][key]}
            for key, label in sorting_labels.items()
        ])
        right.subheader("담당자 재검토")
        right.table([
            {"검토 결과": label, "건수": summary["reviews"][key]}
            for key, label in (("PENDING", "대기"), ("PASS", "통과"), ("REJECT", "제외"))
        ])
    show_csv_download("statistics", {"date_from": start.isoformat(), "date_to": end.isoformat()})


def show_inspection(reference: str):
    st.header("검사 진행 및 결과")
    kind, separator, id_text = reference.partition(":")
    try:
        inspection_id = UUID(id_text)
        if not separator or kind not in ("inspections", "inspection-batches"):
            raise ValueError
    except ValueError:
        st.error("검사 링크 형식이 올바르지 않습니다.")
        return

    st.caption(f"검사 ID · {inspection_id}")
    if st.session_state.get("tracked_reference") != reference:
        st.session_state.tracked_reference = reference
        st.session_state.snapshot = None
        st.session_state.stop_polling = False

    @st.fragment(run_every=None if st.session_state.stop_polling else 2)
    def poll():
        refresh = not st.session_state.stop_polling or st.button("다시 조회")
        if refresh:
            try:
                st.session_state.snapshot = inspection_status(kind, inspection_id)
            except InspectionAPIError as error:
                if error.status_code == 404:
                    st.session_state.snapshot = None
                    if not st.session_state.stop_polling:
                        st.session_state.stop_polling = True
                        st.rerun()
                st.warning(str(error))
            else:
                done = st.session_state.snapshot["status"] in TERMINAL
                if done != st.session_state.stop_polling:
                    st.session_state.stop_polling = done
                    st.rerun()
        if st.session_state.snapshot is not None:
            snapshot = st.session_state.snapshot
            show_results(snapshot, kind)
            if kind == "inspections" and snapshot["status"] == "SUCCEEDED":
                show_defects(snapshot)
                if not demo_enabled() and snapshot.get("sorting_decision") == "REVIEW_REQUIRED":
                    show_review(str(inspection_id))
        elif st.session_state.stop_polling and not refresh:
            st.warning("해당 검사 ID를 찾을 수 없습니다.")

    poll()
    if kind == "inspection-batches" and st.session_state.snapshot and st.session_state.stop_polling:
        details = {
            job["id"]: f"{job['image_filename']} · {job['id'][:8]}"
            for job in st.session_state.snapshot["jobs"]
            if job.get("defect_detection") is not None or job.get("sorting_decision") == "REVIEW_REQUIRED"
        }
        if details:
            selected = st.selectbox(
                "상세 결과를 볼 파일", list(details), index=None, format_func=details.__getitem__
            )
            if selected:
                st.button("파일 상세 열기", on_click=open_history_inspection, args=(selected,))


st.set_page_config(page_title="VisionGuard AI · 사과 검사", layout="wide")
st.title("VisionGuard AI")
pages = ("검사", "이력") if demo_enabled() else ("검사", "이력", "통계")
if demo_enabled():
    st.caption(f"이 탭에서 올린 검사만 볼 수 있습니다. 세션당 시간당 최대 {DEMO_SESSION_IMAGES_PER_HOUR}장입니다.")
view = st.radio("화면", pages, key="dashboard_view", horizontal=True, label_visibility="collapsed")
if view == "이력":
    show_history()
elif view == "통계":
    show_statistics()
else:
    show_upload()
    if reference := st.query_params.get("inspection"):
        show_inspection(reference)
