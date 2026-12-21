import argparse
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from ml.datasets.audit_detection_dataset import audit_dataset, read_box


AFFECTED_LABEL = Path("labels/train/23945062_20211104_133557_241.txt")
EXPECTED_ROW = "1 0.5177329624478442 0.9794853963838664 0.04659248956884562 0.045201668984700974"


def prepare_dataset(source, destination):
    if destination.exists():
        raise FileExistsError(f"출력 경로가 이미 존재합니다: {destination}")
    rows = (source / AFFECTED_LABEL).read_text(encoding="utf-8-sig").splitlines()
    if len(rows) < 6 or rows[5].strip() != EXPECTED_ROW:
        raise ValueError("SSDA v1.0.0의 수정 대상 라벨과 일치하지 않습니다.")
    class_id, x, y, width, height = rows[5].split()
    top = float(y) - float(height) / 2
    clipped_y = (top + 1) / 2
    clipped_height = 1 - top
    rows[5] = f"{class_id} {x} {clipped_y:.12f} {width} {clipped_height:.12f}"
    read_box(rows[5])

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ssda-", dir=destination.parent) as working_dir:
        staging = Path(working_dir).resolve()
        copytree(source / "images", staging / "images")
        copytree(source / "labels", staging / "labels")
        (staging / AFFECTED_LABEL).write_text("\n".join(rows) + "\n", encoding="utf-8")
        report = audit_dataset(staging)
        if report["issues"] or report["cross_split_duplicate_groups"]:
            raise ValueError(json.dumps(report, ensure_ascii=False, indent=2))
        config = (
            f"path: {json.dumps(destination.as_posix(), ensure_ascii=False)}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: scratch\n"
            "  1: pest_damage\n"
        )
        (staging / "dataset.yaml").write_text(config, encoding="utf-8")
        (staging / "audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if staging.parent != destination.parent:
            raise ValueError("임시 경로와 출력 경로는 같은 디렉터리에 있어야 합니다.")
        staging.rename(destination)
    print(f"검증을 마친 학습용 데이터: {destination}")


def main():
    parser = argparse.ArgumentParser(description="SSDA v1.0.0에서 학습용 사본을 생성합니다.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    if destination.is_relative_to(source):
        parser.error("출력 경로는 원본 경로 밖에 있어야 합니다.")
    prepare_dataset(source, destination)


if __name__ == "__main__":
    main()
