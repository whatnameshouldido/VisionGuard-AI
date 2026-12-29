import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def verify(image: Path, dashboard: str):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        owner = browser.new_page()
        owner.goto(dashboard)
        expect(owner.get_by_role("heading", name="이미지 업로드")).to_be_visible(timeout=30_000)
        owner.locator('input[type="file"]').set_input_files(image.resolve())
        expect(owner.get_by_text(image.name, exact=True)).to_be_visible()
        owner.get_by_role("button", name="검사 시작", exact=True).click()
        expect(owner.get_by_text("검사 완료 · 1/1장 처리", exact=True)).to_be_visible(timeout=60_000)
        preview = owner.get_by_role("img", name="결함 위치")
        expect(preview).to_be_visible()
        assert preview.get_attribute("src").startswith("data:image/jpeg;base64,")

        visitor = browser.new_page()
        visitor.goto(owner.url)
        expect(visitor.get_by_text("해당 검사 ID를 찾을 수 없습니다.", exact=True)).to_be_visible(timeout=30_000)
        expect(visitor.get_by_role("img", name="결함 위치")).to_have_count(0)
        visitor.get_by_text("이력", exact=True).click()
        expect(visitor.get_by_text("조건에 맞는 검사 이력이 없습니다.", exact=True)).to_be_visible()
        expect(visitor.get_by_text("통계", exact=True)).to_have_count(0)

        owner.get_by_text("이력", exact=True).click()
        expect(owner.get_by_role("heading", name="검사 이력")).to_be_visible()
        expect(owner.get_by_text("상세 결과를 볼 검사", exact=True)).to_be_visible()
        browser.close()
    print("Demo browser passed: a second browser session cannot open the same inspection URL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--dashboard", default="http://127.0.0.1:8512/")
    args = parser.parse_args()
    verify(args.image, args.dashboard)
