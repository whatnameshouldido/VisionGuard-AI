from uuid import UUID

import streamlit as st

from app.views.inspection_api import InspectionAPIError, inspection_status, submit_images


MAX_FILES = 10
MAX_FILE_BYTES = 10 * 1024 * 1024
TERMINAL = {"SUCCEEDED", "PARTIAL_FAILURE", "FAILED"}
STATUS_LABELS = {
    "PENDING": "대기 중",
    "RUNNING": "검사 중",
    "SUCCEEDED": "검사 완료",
    "PARTIAL_FAILURE": "일부 실패",
    "FAILED": "검사 실패",
}
LABELS = {"FreshApple": "정상", "RottenApple": "부패 의심"}
ERROR_LABELS = {
    "invalid_image": "이미지를 읽을 수 없습니다.",
    "missing_input_or_checkpoint": "이미지 또는 모델 파일을 찾을 수 없습니다.",
    "inference_unavailable": "모델 추론 중 오류가 발생했습니다.",
    "inference_failed": "모델 추론에 실패했습니다.",
    "attempts_exhausted": "최대 시도 횟수에 도달했습니다.",
}


def show_upload():
    st.header("이미지 업로드")
    with st.form("inspection_upload"):
        images = st.file_uploader(
            "사과 사진 선택",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            max_upload_size=10,
            help="한 번에 최대 10장, 파일당 10 MiB까지 올릴 수 있습니다.",
        )
        submitted = st.form_submit_button("검사 시작", type="primary")
    if not submitted:
        return
    if not 1 <= len(images) <= MAX_FILES:
        st.error("이미지를 1장 이상, 최대 10장 선택해 주세요.")
        return
    if any(not 0 < image.size <= MAX_FILE_BYTES for image in images):
        st.error("빈 파일과 10 MiB를 초과하는 파일은 접수할 수 없습니다.")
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
            "판정": LABELS.get(job.get("label"), job.get("label")) or "—",
            "모델 점수": f"{job['confidence']:.1%}" if job.get("confidence") is not None else "—",
            "안내": ERROR_LABELS.get(job.get("error_code"), "") or "—",
        }
        for job in jobs
    ], hide_index=True, width="stretch")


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
            show_results(st.session_state.snapshot, kind)
        elif st.session_state.stop_polling and not refresh:
            st.warning("해당 검사 ID를 찾을 수 없습니다.")

    poll()


st.set_page_config(page_title="VisionGuard AI · 사과 검사", layout="wide")
st.title("VisionGuard AI")
show_upload()
if reference := st.query_params.get("inspection"):
    show_inspection(reference)
