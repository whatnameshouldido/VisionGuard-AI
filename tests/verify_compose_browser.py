import argparse
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from playwright.sync_api import expect, sync_playwright


def expect_result(page):
    expect(page.get_by_role("heading", name="검사 진행 및 결과")).to_be_visible(timeout=90_000)
    expect(page.get_by_text("검사 완료 · 1/1장 처리", exact=True)).to_be_visible(timeout=90_000)
    expect(page.get_by_role("heading", name="파일별 결과")).to_be_visible()
    expect(page.get_by_text(re.compile(r"mobilenet_v3_small \(ONNX Runtime\)"))).to_be_visible()
    expect(page.get_by_role("heading", name="표면 결함 탐지")).to_be_visible()
    expect(page.get_by_test_id("stDataFrame")).to_have_count(2)
    preview = page.get_by_test_id("stImage").locator("img")
    expect(preview).to_be_visible()
    page.wait_for_function(
        """() => Array.from(document.querySelectorAll('[data-testid="stImage"] img'))
            .some(image => image.complete && image.naturalWidth > 0)"""
    )


def verify(image: Path, screenshot: Path, dashboard: str, api: str):
    screenshot.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1080})
        try:
            page.goto(dashboard)
            expect(page.get_by_role("heading", name="이미지 업로드")).to_be_visible(timeout=30_000)
            page.locator('input[type="file"]').set_input_files(image.resolve())
            expect(page.get_by_text(image.name, exact=True)).to_be_visible()
            page.get_by_role("button", name="검사 시작", exact=True).click()
            expect_result(page)

            kind, _, inspection_id = parse_qs(urlsplit(page.url).query)["inspection"][0].partition(":")
            if kind != "inspections":
                raise AssertionError(f"Unexpected inspection URL: {page.url}")
            UUID(inspection_id)
            response = page.request.get(f"{api.rstrip('/')}/api/v1/inspections/{inspection_id}")
            expect(response).to_be_ok()
            job = response.json()
            if (
                job["status"] != "SUCCEEDED"
                or job["image_filename"] != image.name
                or job["label"] != "FreshApple"
                or job["classifier_backend"] != "onnx_runtime"
                or not job["defect_detection"]["preview_available"]
                or "scratch" not in {defect["label"] for defect in job["defect_detection"]["defects"]}
            ):
                raise AssertionError(f"Unexpected inspection result: {job}")
            page.reload()
            expect_result(page)
            expect(page.get_by_text(f"검사 ID · {inspection_id}", exact=True)).to_be_visible()
            print(f"Browser upload and reload passed: {inspection_id} · {job['label']} · scratch", flush=True)
        finally:
            page.screenshot(path=str(screenshot), full_page=True)
            browser.close()


def main():
    parser = argparse.ArgumentParser(description="Verify a fresh Compose stack in Chromium.")
    parser.add_argument("image", type=Path)
    parser.add_argument("screenshot", type=Path)
    parser.add_argument("--dashboard", default="http://127.0.0.1:8502/")
    parser.add_argument("--api", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    verify(args.image, args.screenshot, args.dashboard, args.api)


if __name__ == "__main__":
    main()
